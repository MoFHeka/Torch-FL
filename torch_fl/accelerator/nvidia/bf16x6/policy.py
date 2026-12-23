# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import math
from functools import lru_cache

from .bf16_schedule import HEAD, LIMBS
from .bf16_schedule import LOG2E as LOG2E
from .bf16_schedule import SCALE as SCALE
from .bf16_schedule import Pass as Pass
from .bf16_schedule import terms as terms

BLOCK = 2 * HEAD


def encode_schedule(rounds):
    # Each nibble holds two 2-bit limb indices. A sentinel preserves the final (0, 0).
    pairs = terms(rounds)
    return (1 << (4 * rounds)) | sum(
        (a | (b << 2)) << (4 * i) for i, (a, b) in enumerate(pairs)
    )


def packet_shape(elements):
    return (elements // HEAD**2, LIMBS, HEAD, HEAD)


def validate_pipeline(groups, stages):
    if any(type(n) is not int or n not in (1, 2) for n in (groups, stages)):
        raise ValueError("Expected one or two groups and stages")


def validate_tensor(tensor, query, shape):
    import torch

    if (
        tensor.shape != shape
        or tensor.device != query.device
        or tensor.dtype != torch.float32
        or tensor.layout != torch.strided
    ):
        raise ValueError("Expected matching FP32 inputs on the same device")
    if tensor.is_contiguous() and tensor.data_ptr() % 16:
        raise ValueError("Contiguous inputs require 16-byte alignment")


@lru_cache(maxsize=None)
def device_sms(device):
    import torch

    if device.type == "flagos":
        from torch_fl.flagos import build_info

        if build_info().vendor != "nvidia":
            raise ValueError("Expected NVIDIA FlagOS inputs")
    props = torch.cuda.get_device_properties(device.index)
    if (props.major, props.minor) != (9, 0):
        raise ValueError("Inputs must be on a Hopper (SM 9.0) device")
    return props.multi_processor_count


def require_sm90(device):
    device_sms(device)


def validate_attention_inputs(query, key, value, scale):
    import torch

    if query.device.type not in ("cuda", "flagos"):
        raise ValueError("Expected CUDA or FlagOS inputs")
    if query.ndim != 4 or key.ndim != 4 or query.shape[-1] != HEAD:
        raise ValueError("Expected [B,H,S,64]")
    if (
        min(query.shape) <= 0
        or key.size(2) <= 0
        or query.size(0) * query.size(1) > 65535
    ):
        raise ValueError("Expected positive lengths and at most 65535 batch-head pairs")
    if not math.isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("Expected finite FP32 scale")
    validate_tensor(query, query, query.shape)
    for tensor in (key, value):
        validate_tensor(tensor, query, (*query.shape[:2], key.size(2), HEAD))
    device_sms(query.device)
    heads = query.size(0) * query.size(1)
    padded = (max(query.size(2), key.size(2)) + BLOCK - 1) // BLOCK * BLOCK
    if heads * padded * HEAD * LIMBS >= 2**31:
        raise ValueError("Shape exceeds packed indexing limits")
    return query.size(2) == key.size(2) and query.size(2) % BLOCK == 0


def validate_tiles(xs, groups):
    if len(xs) not in (3, 4):
        raise ValueError("Expected Q, K, V and optional dO")
    q, k = xs[:2]
    if any(t.size(2) % (HEAD * groups) for t in (q, k)):
        raise ValueError("Expected complete compute tiles")
    if any(not x.is_contiguous() for x in xs):
        raise ValueError("Packing requires contiguous inputs")


def batch_size(heads, limit):
    if limit is None:
        return heads
    return min(limit, heads)


def ordered_splits(keys, groups, heads, queries):
    splits = keys // (groups * HEAD)
    if splits * heads * queries * HEAD >= 2**31:
        raise ValueError("Ordered workspace exceeds 32-bit indexing, reduce head_batch")
    return splits


def resolve_reduction(reduction, deterministic, head_batch, rounds):
    """Default to split. An explicit bool selects ordered or bulk fused backward."""
    terms(rounds)
    if deterministic is not None and type(deterministic) is not bool:
        raise TypeError("deterministic must be a bool or None")
    if reduction is None:
        reduction = {None: "split", True: "ordered", False: "bulk"}[deterministic]
    if reduction not in ("split", "ordered", "bulk"):
        raise ValueError("Unknown dQ reduction")
    if deterministic is not None and deterministic != (reduction != "bulk"):
        raise ValueError("Reduction conflicts with deterministic")
    if reduction != "split" and rounds != 6:
        raise ValueError("Fused backward requires six products")
    if head_batch is not None:
        if reduction != "ordered":
            raise ValueError("Head batching requires ordered reduction")
        if type(head_batch) is not int or head_batch <= 0:
            raise ValueError("Head batch must be a positive integer")
    return reduction


def validate_backward(reduction):
    if reduction != "bulk":
        return
    import torch

    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Bulk dQ conflicts with PyTorch deterministic algorithms")
