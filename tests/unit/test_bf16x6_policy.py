# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import pytest

_PKG = "torch_fl_bf16x6_unit"
_ROOT = (
    Path(__file__).resolve().parents[2]
    / "torch_fl"
    / "accelerator"
    / "nvidia"
    / "bf16x6"
)


def _load_submodule(name):
    full = f"{_PKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    if _PKG not in sys.modules:
        pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader(_PKG, loader=None, is_package=True)
        )
        pkg.__path__ = [str(_ROOT)]
        sys.modules[_PKG] = pkg
    spec = importlib.util.spec_from_file_location(full, _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


schedule = _load_submodule("bf16_schedule")
policy = _load_submodule("policy")


def test_reduction_defaults_and_conflicts():
    for flag, mode in ((None, "split"), (True, "ordered"), (False, "bulk")):
        assert policy.resolve_reduction(None, flag, None, 6) == mode
        assert policy.resolve_reduction(mode, None, None, 6) == mode
        assert policy.resolve_reduction(mode, mode != "bulk", None, 6) == mode
    assert policy.resolve_reduction(None, True, 56, 6) == "ordered"
    for count in (4, 5, 6):
        assert policy.resolve_reduction("split", True, None, count) == "split"

    for args in (
        ("bulk", True, None, 6),
        ("ordered", False, None, 6),
        ("split", False, None, 6),
        (None, True, None, 5),
        (None, False, 1, 6),
        (None, True, 0, 6),
        ("unknown", None, None, 6),
    ):
        with pytest.raises(ValueError):
            policy.resolve_reduction(*args)
    with pytest.raises(TypeError):
        policy.resolve_reduction(None, 1, None, 6)


def test_head_batch_and_splits():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            policy.resolve_reduction(None, True, bad, 6)
    assert policy.batch_size(3, None) == 3
    assert policy.batch_size(3, 10) == 3
    assert policy.batch_size(3, 2) == 2
    assert policy.ordered_splits(1024, 2, 56, 1024) == 8
    with pytest.raises(ValueError, match="reduce head_batch"):
        policy.ordered_splits(4096, 2, 256, 4096)


def test_schedule_encoding_and_codegen(tmp_path):
    for count, first in (
        (4, ((1, 1),)),
        (5, ((2, 0), (1, 1))),
        (6, ((2, 0), (1, 1), (0, 2))),
    ):
        expected = first + ((1, 0), (0, 1), (0, 0))
        assert schedule.terms(count) == expected
        bits = policy.encode_schedule(count)
        decoded = []
        while bits > 1:
            decoded.append((bits & 3, (bits >> 2) & 3))
            bits >>= 4
        assert bits == 1
        assert tuple(decoded) == expected

    for count in (0, 3, 7, 6.0, None):
        with pytest.raises(ValueError):
            policy.resolve_reduction(None, None, None, count)

    inc = tmp_path / "bf16x6_schedule.inc"
    schedule.generate(inc)
    text = inc.read_text(encoding="utf-8")
    assert "enum class Pass" in text
    assert "constexpr int Planes = 3;" in text
    assert "constexpr int D = 64;" in text
    assert "Schedule<6>" in text
    assert "constexpr float scale" not in text


def test_device_properties_are_cached_per_device(monkeypatch):
    from collections import namedtuple
    from types import SimpleNamespace

    calls = []

    def properties(index):
        calls.append(index)
        return SimpleNamespace(
            major=9, minor=index // 2, multi_processor_count=100 + index
        )

    cuda = SimpleNamespace(get_device_properties=properties)
    torch = SimpleNamespace(cuda=cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)

    device = namedtuple("Device", "type index")
    policy.device_sms.cache_clear()
    try:
        for index in (0, 1, 0, 1):
            assert policy.device_sms(device("cuda", index)) == 100 + index
        assert calls == [0, 1]
        with pytest.raises(ValueError, match="Hopper"):
            policy.device_sms(device("cuda", 2))
    finally:
        policy.device_sms.cache_clear()
