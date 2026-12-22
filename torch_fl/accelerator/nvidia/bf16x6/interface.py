# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from .policy import (
    BLOCK,
    resolve_reduction,
    validate_attention_inputs,
    validate_backward,
    validate_tensor,
)


def _pad(tensor):
    extra = -tensor.size(2) % BLOCK
    if not extra:
        return tensor.detach().contiguous()
    return F.pad(
        tensor.detach(), (0, 0, 0, extra) if tensor.ndim == 4 else (0, extra)
    ).contiguous()


def _trim(tensor, length):
    return tensor[:, :, :length].contiguous()


class Attention:
    """FP32 forward and backward calls matching the native D64 saved-state contract."""

    def __init__(self, factory, *, overlap=True, **options):
        self._factory = factory
        self._options = dict(overlap=overlap, **options)

    def forward(self, query, key, value, scale, *, save_stats=False):
        """Return O and either natural-log LSE or stacked reference and reciprocal."""
        aligned = validate_attention_inputs(query, key, value, scale)
        if save_stats and not aligned:
            raise ValueError(
                "Paired row statistics require complete self-attention tiles"
            )
        with torch.cuda.device(query.device.index):
            q, k, v = map(_pad, (query, key, value))
            op = self._factory(
                scale=float(scale),
                valid_keys=key.size(2),
                save_stats=save_stats,
                **self._options,
            )((q, k, v))
            op.forward()
            out, saved = op.forward_state()
            state = saved if save_stats else _trim(saved, query.size(2))
            return _trim(out, query.size(2)), state

    def backward(
        self,
        grad_output,
        query,
        key,
        value,
        output,
        lse,
        scale,
        *,
        deterministic=None,
        head_batch=None,
    ):
        """Compute dQ, dK, and dV from caller-owned state without replaying forward."""
        paired = lse.ndim == 4
        reduction = resolve_reduction(None, deterministic, head_batch, 6)
        aligned = validate_attention_inputs(query, key, value, scale)
        for tensor in (grad_output, output):
            validate_tensor(tensor, query, query.shape)
        shape = query.shape[:-1]
        validate_tensor(lse, query, (2, *shape) if paired else shape)
        if not aligned and (paired or reduction != "split"):
            raise ValueError(
                "Paired statistics and fused backward require complete "
                "self-attention tiles"
            )
        validate_backward(reduction)
        with torch.cuda.device(query.device.index):
            if paired:
                maximum, inverse = lse.contiguous().unbind()
            else:
                maximum, inverse = _pad(lse), None
            op = self._factory(
                scale=float(scale),
                valid_keys=key.size(2),
                reduction=reduction,
                head_batch=head_batch,
                saved_output=_pad(output),
                saved_stats=(maximum, inverse),
                **self._options,
            )(tuple(map(_pad, (query, key, value, grad_output))))
            op.backward()
            dq, dk, dv = op.gradients()
            return (
                _trim(dq, query.size(2)),
                _trim(dk, key.size(2)),
                _trim(dv, key.size(2)),
            )
