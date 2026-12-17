# Variates

A Lean 4 library for sampling from probability distributions. It reproduces the samplers of [NumPy](https://numpy.org/) on the same generator, from the
[PCG64](https://github.com/LeanMachineLearning/PCG64) package, so that its distributions are as correct as NumPy's: a program seeded with `n`
draws, bit for bit, what its NumPy version draws from [`numpy.random.default_rng(n)`](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng).

Variates follows NumPy 2.5.5 as built on macOS arm64, where the CI runs. There, clang fuses each
`a * b + c` of the samplers into a single `fma`, and Variates calls `Float.fma` at the same places.
A build of NumPy without this fusion rounds twice and may differ in the last bit. Other versions of
NumPy may draw differently. Three differences are deliberate:

* no parameter may be NaN or infinite, while NumPy accepts such parameters in `normal`,
  `exponential`, `gamma`, `beta` and `pareto`, and draws `nan`, `inf` or `0` from them;
* `uniform low high` needs `low < high`, while NumPy's `uniform(1, 1)` draws `1.0`;
* `geometric` always returns, while NumPy's `geometric` loops forever on a few draws close to `1`
  for some `p ≥ 1 / 3`, where rounding stops its cumulative sum short of the draw, as
  [explained below](#the-geometric-loop).

<p align="center">
  <img src="assets/histogram.svg" alt="3D histogram of 1,000,000 disjoint pairs of standardNormal draws on an 11 × 11 grid of [−2.75, 2.75)²: the bars follow the bell of the standard normal density, chi-squared test p = 0.16" width="760">
</p>

Each distribution is a value of type `Distribution α`, sampled with `←` in a `do` block of
`VariatesT m`, for a monad `m` that throws `IO.Error` such as `IO`; `d.drawUnchecked` draws without
checking the parameters in any monad:

| NumPy                                                   | Variates                                            |
| ------------------------------------------------------- | --------------------------------------------------- |
| `rng.random()`                                          | `← random`                                          |
| `rng.uniform(2, 5)`                                     | `← uniform 2 5`                                     |
| `rng.normal(1, 2)`, `rng.standard_normal()`             | `← normal 1 2`, `← standardNormal`                  |
| `rng.exponential(2)`, `rng.standard_exponential()`      | `← exponential 2`, `← standardExponential`          |
| `rng.integers(6)`, `rng.integers(-5, 5, endpoint=True)` | `← uniformInt 6`, `← uniformBoundedInt (-5) 5 true` |
| `rng.binomial(10, 0.3)`                                 | `← binomial 10 0.3`                                 |
| `rng.poisson(3)`                                        | `← poisson 3`                                       |
| `rng.geometric(0.2)`                                    | `← geometric 0.2`                                   |
| `rng.gamma(2, 3)`, `rng.standard_gamma(2)`              | `← gamma 2 3`, `← standardGamma 2`                  |
| `rng.beta(2, 5)`                                        | `← beta 2 5`                                        |
| `rng.standard_cauchy()`                                 | `← standardCauchy`                                  |
| `rng.pareto(3)`                                         | `← pareto 3`                                        |

The other distributions are `normalOfVariance`, `bernoulli`, `uniformNat` and `uniformBoundedNat`.
New distributions are built with `<$>` and `<*>`: `(fun z ↦ z * z) <$> standardNormal` is the
chi-squared distribution with one degree of freedom, and `standardCauchy` is
`(· / ·) <$> standardNormal <*> standardNormal`. Such a distribution checks the parameters of all
its parts before it draws anything, then draws them from left to right.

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
import Variates

open Variates

/-- The larger of two uniform draws: the beta distribution of parameters `2` and `1`. -/
def maxOfTwo : Distribution Float := max <$> random <*> random

/-- A normal draw plus the larger of two uniform draws. -/
def prog : VariatesT IO Float := do
  let x ← normal 1 2
  let y ← maxOfTwo
  return x + y

def main : IO Unit := do
  IO.println (← prog.runWith 0)       -- 1.521247
  IO.println (← IO.runVariates prog)  -- a different draw at each run
```

With the seed 0, the first line shows the same draw as this NumPy code, up to how the number is
printed:

```python
rng = numpy.random.default_rng(0)
rng.normal(1, 2) + max(rng.random(), rng.random())
```

## The geometric loop

For `p ≥ 1 / 3`, NumPy's `geometric` draws `u` uniform in `[0, 1)`, then adds the probabilities
`p`, `p (1 - p)`, `p (1 - p) ^ 2`, … of `1, 2, 3, …` trials until their sum reaches `u`. In floating
point, the sum stops growing once these probabilities are too small to change it, and it can stop
below the largest draws: for `p = 0.7`, it stays at `1 - 3 * 2 ^ (-53)` from the 31st trial on, so
NumPy loops forever on the draws `1 - 2 ^ (-52)` and `1 - 2 ^ (-53)`. Such draws are very rare:
only about one `p ≥ 1 / 3` in five has any, and then only a few of the `2 ^ 53` possible draws, so
that a draw hangs NumPy with a probability of about `10 ^ (-15)` at most. Variates returns as soon
as the sum stops growing, with the number of trials reached, `32` for `p = 0.7`. A sum that has
stopped growing never grows again, so these are exactly the draws on which NumPy never returns: on
every other draw, Variates returns the same count as NumPy.

## Organization

* `Variates/Core`: the `VariatesT` monad transformer, the draws taken straight from the generator,
  Lemire's bounded integers and the ziggurat
* `Variates/Distribution.lean`: `Distribution` and its sampling
* `Variates/Continuous`, `Variates/Discrete`: the distributions, one family per file

## Checks

The scripts need NumPy 2.5.5.

```bash
python3 scripts/check_numpy.py   # same draws as NumPy on five programs
python3 scripts/bench_numpy.py   # running time against NumPy
```

`lake test` also runs goodness-of-fit tests that do not rely on NumPy: `uniform` must pass the
Anderson–Darling test at level 1% on 100000 draws.

## License

Variates is released under the Apache License 2.0, see [LICENSE](LICENSE). The samplers are
translated from [NumPy](https://github.com/numpy/numpy), and the ziggurat tables are copied from it.
The headers of these files give the copyright notices of the original code, and
[LICENSES/NumPy.md](LICENSES/NumPy.md) reproduces its licenses.
