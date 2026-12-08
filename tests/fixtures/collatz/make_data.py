"""Regenerate data.json: 2,400 Collatz total stopping times, 200 random integers at each of 12 bit lengths.

Usage: python make_data.py data.json

build(bits=WIDE_BITS, seed=WIDE_SEED) gives a second data set, generated in the tests instead of
stored, whose blocks run from 10-bit to 768-bit integers. A block's total stopping time sets the
likelihood precision of its drift, so there the precisions of log_mu span a factor of about 90.
"""
import json
import math
import random
import sys


def stopping_time(n: int) -> int:
    """Steps of the shortcut map T(n) = n/2 (n even), (3n+1)/2 (n odd) needed to reach 1."""
    k = 0
    while n != 1:
        n = (3 * n + 1) >> 1 if n & 1 else n >> 1
        k += 1
    return k


BITS = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768]
SEED = 20261207
WIDE_BITS = [10, 12, 14, 16, 20, 24, 32, 48, 96, 192, 384, 768]
WIDE_SEED = 20261208
PER_BLOCK = 200


def build(bit_lengths=None, seed: int = SEED) -> dict:
    bit_lengths = BITS if bit_lengths is None else list(bit_lengths)
    rng = random.Random(seed)
    block, a, t = [], [], []
    for b_idx, bits in enumerate(bit_lengths, start=1):
        for _ in range(PER_BLOCK):
            n = rng.randrange(1 << (bits - 1), 1 << bits)
            block.append(b_idx)
            a.append(math.log(n))
            t.append(float(stopping_time(n)))
    return {"N": len(t), "B": len(bit_lengths), "block": block, "a": a, "t": t}


if __name__ == "__main__":
    with open(sys.argv[1], "w") as handle:
        json.dump(build(), handle)
