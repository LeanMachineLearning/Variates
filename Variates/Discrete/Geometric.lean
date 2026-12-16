/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import FFI.Float
public import Variates.Continuous.Exponential

/-!
# Geometric distributions

This file implements the two samplers behind NumPy's `Generator.geometric`, the number of trials of
probability `p` up to the first success: walking up the cumulative distribution when `p ≥ 1 / 3`,
and inverting it with an exponential draw below. `geometricDraw` chooses between them.

## Main definitions

* `geometricSearch`: NumPy's `random_geometric_search`
* `geometricInversion`: NumPy's `random_geometric_inversion`
* `geometricDraw`: NumPy's `random_geometric`, which chooses between the two
* `geometric`: the geometric distribution, as NumPy's `Generator.geometric`

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-- The first number of trials `x` whose cumulative probability `sum` reaches `u`, the probability
of `x` trials exactly being `prod`, as the loop of `random_geometric_search`. -/
partial def geometricSearchLoop (q u sum prod : Float) (x : Nat) : Nat :=
  if u > sum then
    let prod := prod * q
    geometricSearchLoop q u (sum + prod) prod (x + 1)
  else x

/-- Sample the geometric distribution of parameter `p` by walking up its cumulative distribution
from one uniform draw, as NumPy's `random_geometric_search`, used when `p ≥ 1 / 3`. -/
@[inline] def geometricSearch (p : Float) : VariatesT m Nat := do
  return geometricSearchLoop (1.0 - p) (← nextDouble) p p 1

/-- Sample the geometric distribution of parameter `p` as `⌈-e / log (1 - p)⌉` for a standard
exponential draw `e`, as NumPy's `random_geometric_inversion`, used when `p < 1 / 3`. A quotient
of `2 ^ 63` or more, for a tiny `p`, gives `2 ^ 63 - 1`, the largest `int64_t`, as in NumPy. -/
@[inline] def geometricInversion (p : Float) : VariatesT m Nat := do
  let z := Float.ceil (-(← standardExponential.drawUnchecked) / Float.log1p (-p))
  return if z ≥ 9.223372036854776e18 then 9223372036854775807 else z.toUInt64.toNat

/-- Draw from the geometric distribution of parameter `p`, for `0 < p ≤ 1`, as NumPy's
`random_geometric`: by `geometricSearch` when `p ≥ 1 / 3` and by `geometricInversion` below. -/
@[inline] def geometricDraw (p : Float) : VariatesT m Nat :=
  if p ≥ 0.333333333333333333333333 then geometricSearch p else geometricInversion p

/-- The geometric distribution of the number of independent trials of probability `p` up to the
first success, as NumPy's `Generator.geometric`: `← geometric 0.2` is `rng.geometric(0.2)`.
Invalid unless `0 < p ≤ 1`. -/
@[inline] def geometric (p : Float) : Distribution Nat where
  check := do unless p > 0 && p ≤ 1 do throw "p <= 0, p > 1 or p contains NaNs"
  draw := geometricDraw p

end Variates
