# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from enum import IntEnum
from math import e, log2
from pathlib import Path

HEAD = 64
LIMBS = 3
LOG2E = log2(e)
SCALE = HEAD**-0.5
TERMS = ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))


class Pass(IntEnum):
    FORWARD = 0
    QUERY = 1
    KEY_VALUE = 2
    ORDERED = 3
    BULK = 4


def terms(count):
    if type(count) is not int or count not in (4, 5, 6):
        raise ValueError("Expected 4, 5, or 6 BF16 products")
    return tuple(
        pair
        for pair in TERMS
        if sum(pair) < 2
        or pair == (1, 1)
        or count == 6
        or (count == 5 and pair == (2, 0))
    )


def generate(path):
    passes = ", ".join(f"{p.name} = {p.value}" for p in Pass)
    lines = [
        "#pragma once",
        "namespace flagos::nvidia::bf16x6::schedule {",
        f"enum class Pass {{ {passes} }};",
        f"constexpr int Planes = {LIMBS};",
        f"constexpr int D = {HEAD};",
        f"constexpr float log2e = {LOG2E}f;",
        "template<int R> struct Schedule;",
    ]
    for count in (4, 5, 6):
        pairs = ", ".join(f"{{{a},{b}}}" for a, b in terms(count))
        lines.append(
            f"template<> struct Schedule<{count}> "
            f"{{ static constexpr int pairs[][2] = {{{pairs}}}; }};"
        )
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
