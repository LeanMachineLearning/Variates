/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré

This file contains code translated to Lean from NumPy 2.5.5 and modified. The original code is in
`numpy/random/src/distributions/distributions.c`, which these notices cover:
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
Copyright (c) 2019 Kevin Sheppard. All rights reserved.
It is released under the BSD 3-Clause license, reproduced in the file LICENSES/NumPy.md.
-/
module

public import Variates.Continuous.Gamma

/-!
# Beta distributions

This file implements NumPy's `random_beta`: Jöhnk's algorithm when both parameters are at most
`1`, and the ratio `x / (x + y)` of two gamma draws otherwise. `betaDraw` chooses between them.

## Main definitions

* `betaJohnk`: Jöhnk's algorithm, the loop of `random_beta` when `a ≤ 1` and `b ≤ 1`
* `betaDraw`: NumPy's `random_beta`
* `beta`: the beta distribution, as NumPy's `Generator.beta`

## References

* M. D. Jöhnk, *Erzeugung von betaverteilten und gammaverteilten Zufallszahlen*, Metrika 8 (1964),
  5-15.
* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-- Sample the beta distribution of parameters `0 < a ≤ 1` and `0 < b ≤ 1` by Jöhnk's algorithm,
as the loop of NumPy's `random_beta`: two uniform draws `u` and `v` give `x = u ^ (1 / a)` and
`y = v ^ (1 / b)`, and `x / (x + y)` is accepted when `x + y ≤ 1`. When `x` or `y` underflows to
`0`, the ratio is computed from the logarithms of `x` and `y`, as NumPy does. -/
partial def betaJohnk (a b : Float) : VariatesT m Float := do
  let u ← nextDouble
  let v ← nextDouble
  let x := u ^ (1.0 / a)
  let y := v ^ (1.0 / b)
  let xpy := x + y
  -- `u = v = 0`, about one draw in `10 ^ 106`, is rejected.
  if xpy ≤ 1.0 && u + v > 0.0 then
    if x > 0 && y > 0 then return x / xpy
    let delta := Float.log u / a - Float.log v / b
    if delta > 0 then return Float.exp (-Float.log1p (Float.exp (-delta)))
    return Float.exp (delta - Float.log1p (Float.exp delta))
  betaJohnk a b

/-- Draw from the beta distribution of parameters `a > 0` and `b > 0`, as NumPy's `random_beta`:
when both are below `3e-103`, `1` with probability `a / (a + b)` and `0` otherwise, from one uniform
draw; by `betaJohnk` when both are at most `1`; and as `x / (x + y)` for gamma draws `x` and `y` of
shapes `a` and `b` otherwise. -/
@[inline] def betaDraw (a b : Float) : VariatesT m Float :=
  if a ≤ 1.0 && b ≤ 1.0 then
    if a < 3e-103 && b < 3e-103 then do
      return if (a + b) * (← nextDouble) < a then 1.0 else 0.0
    else betaJohnk a b
  else do
    let x ← standardGammaDraw a
    let y ← standardGammaDraw b
    return x / (x + y)

/-- The beta distribution of parameters `a` and `b`, as NumPy's `Generator.beta`:
`← beta 2 5` is `rng.beta(2, 5)`. Invalid unless `a > 0` and `b > 0`, and, unlike in NumPy, when
one of them is NaN or infinite. -/
@[inline] def beta (a b : Float) : Distribution Float where
  check := do
    if a ≤ 0 then throw "a <= 0"
    if b ≤ 0 then throw "b <= 0"
    checkFinite "a" a
    checkFinite "b" b
  draw := betaDraw a b

end Variates
