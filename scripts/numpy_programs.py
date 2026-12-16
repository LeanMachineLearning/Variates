"""The programs of `NumpyPrograms.lean`, written with NumPy.

Each program of `PROGRAMS` takes a `numpy.random.Generator` and a number of rounds, and returns the
lines that its Lean counterpart prints.
"""

import struct

import numpy as np


def bits(x):
    """The bits of a float, as Lean's `Float.toBits` prints them."""
    return str(struct.unpack("<Q", struct.pack("<d", x))[0])


def integers(rng, n):
    out = []
    for _ in range(n):
        out.append(str(rng.integers(1000)))
        out.append(str(rng.integers(-5, 5, endpoint=True)))
        out.append(str(rng.integers(2**40)))
    return out


def floats(rng, n):
    out = []
    for _ in range(n):
        out.append(bits(rng.random()))
        out.append(bits(rng.uniform(-3, 7)))
        out.append(bits(rng.normal(1, 2)))
        out.append(bits(rng.exponential(0.5)))
    return out


def binomials(rng, n):
    out = []
    for _ in range(n):
        for k, p in [(10, 0.3), (10, 0.7), (1000, 0.3), (1000, 0.7), (1, 0.5)]:
            out.append(str(rng.binomial(k, p)))
    return out


def counts(rng, n):
    out = []
    for _ in range(n):
        for lam in [0, 0.5, 3, 9.99, 10, 30, 1e6, 1e15]:
            out.append(str(rng.poisson(lam)))
        for p in [1, 0.5, 1 / 3, 0.2, 1e-3, 1e-12]:
            out.append(str(rng.geometric(p)))
    return out


def arrays(rng, n):
    lo, hi = np.array([0.0, -1, 10]), np.array([1.0, 1, 20])
    out = []
    for _ in range(n):
        out += [bits(x) for x in rng.uniform(-3, 7, 3)]
        out += [bits(x) for x in np.ravel(rng.normal(1, 2, (2, 2)))]
        out += [bits(x) for x in rng.standard_exponential(2)]
        out += [str(x) for x in rng.integers(1000, size=3)]
        out += [str(x) for x in rng.binomial(10, 0.3, 2)]
        out += [bits(x) for x in np.ravel(rng.uniform(lo, hi, (2, 3)))]
    return out


PROGRAMS = {"integers": integers, "floats": floats, "binomials": binomials, "counts": counts,
            "arrays": arrays}


def reference(rng, n):
    """The reference program, draw for draw as in Lean."""
    acc = 0.0
    for _ in range(n):
        k = float(rng.binomial(20, 0.3))
        x = rng.standard_normal()
        e = rng.exponential(2)
        u = rng.uniform(0, 1)
        acc = acc + k * x + e * u
    return acc


def reference_vectorized(rng, n):
    """The reference program with each law drawn `n` times at once, so the draws come in another
    order and the result differs."""
    k = rng.binomial(20, 0.3, n)
    x = rng.standard_normal(n)
    e = rng.exponential(2, n)
    u = rng.uniform(0, 1, n)
    return float(np.sum(k * x + e * u))
