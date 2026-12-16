# Variates

A Lean 4 library for sampling from probability distributions. It reproduces the samplers of [NumPy](https://numpy.org/) on the same generator, from the
[PCG64](https://github.com/LeanMachineLearning/PCG64) package, so that its distributions are as correct as NumPy's: a program seeded with `n`
draws, bit for bit, what its NumPy version draws from [`numpy.random.default_rng(n)`](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng).

Variates follows NumPy 2.5.5 as built on macOS arm64, where the CI runs. There, clang fuses each
`a * b + c` of the samplers into a single `fma`, and Variates calls `Float.fma` at the same places.
A build of NumPy without this fusion rounds twice and may differ in the last bit. Other versions of
NumPy may draw differently. One difference is deliberate: no parameter may be NaN or infinite, while
NumPy accepts such parameters in `normal` and `exponential` and draws `nan` or `inf` from them.

<p align="center">
  <img src="assets/histogram.svg" alt="3D histogram of 1,000,000 disjoint pairs of standardNormal draws on an 11 × 11 grid of [−2.75, 2.75)²: the bars follow the bell of the standard normal density, chi-squared test p = 0.16" width="760">
</p>

Each distribution is a value of type `Distribution α`, sampled with `←` in a `do` block of
`VariatesT m`, for a monad `m` that throws `IO.Error` such as `IO`; `d.drawUnchecked` draws without
checking the parameters in any monad. Applied
to a shape, it is the distribution of an array of that shape, an `NDArray` of the
[Numeric](https://github.com/LeanMachineLearning/Numeric) package, as with NumPy's `size` argument:

| NumPy | Variates |
| --- | --- |
| `rng.random()`, `rng.random(5)` | `← random`, `← random [5]` |
| `rng.uniform(2, 5, (2, 3))` | `← uniform 2 5 [2, 3]` |
| `rng.normal(1, 2)`, `rng.standard_normal(4)` | `← normal 1 2`, `← standardNormal [4]` |
| `rng.exponential(2, 3)`, `rng.standard_exponential()` | `← exponential 2 [3]`, `← standardExponential` |
| `rng.integers(6, size=3)`, `rng.integers(-5, 5, endpoint=True)` | `← (uniformInt 6) [3]`, `← uniformBoundedInt (-5) 5 true` |
| `rng.binomial(10, 0.3, 4)` | `← binomial 10 0.3 [4]` |
| `rng.poisson(3, 5)`, `rng.geometric(0.2)` | `← poisson 3 [5]`, `← geometric 0.2` |
| `rng.uniform(low, high, (n, d))` with arrays `low`, `high` | `← Distribution.each (NDArray.zipWith! uniform low high) [n, d]` |

The other distributions are `normalOfVariance`, `bernoulli`, `uniformNat` and `uniformBoundedNat`.
A shape that follows a distribution with a parameter left to its default value, as `endpoint` in
`uniformInt 6`, needs parentheses: `(uniformInt 6) [3]`. For the same reason, such a distribution
is passed to `zipWith!` as a function of its other parameters: `NDArray.zipWith! (normal · ·) loc
scale`. New distributions are built with `<$>`
and `<*>`: `(fun z ↦ z * z) <$> standardNormal` is the chi-squared distribution with one degree of
freedom.

## Installation

Add to your `lakefile.toml`:

```toml
[[require]]
name = "Variates"
git = "https://github.com/LeanMachineLearning/Variates"
rev = "main"
```

Variates uses the toolchain `leanprover/lean4:v4.37.0-rc1`.

## Example

A sampling program has type `VariatesT m α`. Run it with a seed with `VariatesT.runWith`, or with
the global generator, seeded from the system, with `IO.runVariates`.

```lean
import Numeric
import Variates

open Numeric Variates

def prog : VariatesT IO (List Float × Nat × Int) := do
  let xs := [← normal 0 1, ← normal 0 1, ← normal 0 1]
  let k ← binomial 10 0.3
  let i ← uniformInt 6
  return (xs, k, i)

/-- `n` points uniform in the box `[0, 1) × [-1, 1) × [10, 20)`. -/
def box (n : Nat) : VariatesT IO (NDArray Float) :=
  Distribution.each (NDArray.zipWith! uniform (.ofList1 [0, -1, 10]) (.ofList1 [1, 1, 20])) [n, 3]

def main : IO Unit := do
  -- ([0.304717, -1.039984, 0.750451], (4, 1))
  IO.println (← prog.runWith 42)
  -- [[ 6.36961687e-01 -4.60426572e-01  1.04097352e+01]
  --  [ 1.65276355e-02  6.26540478e-01  1.91275558e+01]]
  IO.println (← (box 2).runWith 0)
  -- a different draw at each run
  IO.println (← IO.runVariates (exponential 2 [3]).sample)
```

With the seeds 42 and 0, the first two `IO.println` show the same draws as this NumPy code, up to
how the numbers are printed:

```python
rng = numpy.random.default_rng(42)
[rng.normal(0, 1) for _ in range(3)], rng.binomial(10, 0.3), rng.integers(6)
numpy.random.default_rng(0).uniform([0, -1, 10], [1, 1, 20], (2, 3))
```

## Organization

* `Variates/Core`: the `VariatesT` monad, the draws taken straight from the generator, Lemire's
  bounded integers and the ziggurat
* `Variates/Distribution`: `Distribution`, its sampling, and the arrays of draws
* `Variates/Continuous`, `Variates/Discrete`: the distributions, one family per file

Everything about arrays is done by Numeric: Variates only draws their entries.

## Checks

The scripts need NumPy 2.5.5.

```bash
python3 scripts/check_numpy.py   # same draws as NumPy on five programs
python3 scripts/bench_numpy.py   # running time against NumPy
```

`lake test` also runs goodness-of-fit tests that do not rely on NumPy: `uniform` must pass the
Anderson–Darling test at level 1% on 100000 draws.
