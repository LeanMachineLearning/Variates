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

public import Variates.Continuous.Exponential
public import Variates.Continuous.Normal

/-!
# Gamma distributions

This file implements NumPy's `random_standard_gamma`: a rejection loop on uniform and exponential
draws when the shape is below `1`, the exponential distribution at `1`, and the method of Marsaglia
and Tsang beyond. `standardGammaDraw` chooses between them.

## Main definitions

* `standardGammaSmall`: the loop of `random_standard_gamma` when `shape < 1`
* `marsagliaTsang`: the loop of `random_standard_gamma` when `shape > 1`
* `standardGammaDraw`: NumPy's `random_standard_gamma`, which chooses between the two
* `standardGamma`: the gamma distribution of scale `1`, as NumPy's `Generator.standard_gamma`
* `gamma`: the gamma distribution, as NumPy's `Generator.gamma`

## Implementation notes

The samplers compute `a * b + c` with `Float.fma` where clang contracts NumPy's expression into a
fused multiply-add, as it does on arm64. A NumPy built without that contraction rounds twice and
may differ in the last bit.

## References

* G. Marsaglia and W. W. Tsang, *A simple method for generating gamma variables*, ACM Transactions
  on Mathematical Software 26 (2000), 363-372.
* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-- Sample the gamma distribution of shape `0 < shape < 1` and scale `1`, as the loop of NumPy's
`random_standard_gamma` for such shapes: a uniform draw `u` and an exponential draw `v` give a
candidate, accepted when it does not exceed `v` or `v + y`. -/
partial def standardGammaSmall (shape : Float) : VariatesT m Float := do
  let u ← nextDouble
  let v ← standardExponential.drawUnchecked
  if u ≤ 1.0 - shape then
    let x := u ^ (1.0 / shape)
    if x ≤ v then return x
  else
    let y := -Float.log ((1 - u) / shape)
    let x := Float.fma shape y (1.0 - shape) ^ (1.0 / shape)
    if x ≤ v + y then return x
  standardGammaSmall shape

/-- A standard normal draw `x` with `v = 1 + c * x` positive, and `v`, as the inner loop of the
method of Marsaglia and Tsang in NumPy's `random_standard_gamma`. -/
partial def marsagliaTsangCandidate (c : Float) : VariatesT m (Float × Float) := do
  let x ← standardNormal.drawUnchecked
  let v := Float.fma c x 1.0
  if v ≤ 0.0 then marsagliaTsangCandidate c else return (x, v)

/-- Sample the gamma distribution of shape `b + 1 / 3` and scale `1`, for `c = 1 / √(9 b)`, by the
method of Marsaglia and Tsang, as the loop of NumPy's `random_standard_gamma` when the shape
exceeds `1`. -/
partial def marsagliaTsang (b c : Float) : VariatesT m Float := do
  let (x, v) ← marsagliaTsangCandidate c
  let v := v * v * v
  let u ← nextDouble
  if u < Float.fma (-(0.0331 * (x * x))) (x * x) 1.0 then return b * v
  -- `u` can be zero: `log u` is then `-∞` and the candidate is accepted, as in NumPy.
  if Float.log u < Float.fma (0.5 * x) x (b * (1.0 - v + Float.log v)) then return b * v
  marsagliaTsang b c

/-- Draw from the gamma distribution of shape `shape ≥ 0` and scale `1`, as NumPy's
`random_standard_gamma`: by `standardGammaSmall` below `1`, by `standardExponential` at `1` and by
`marsagliaTsang` beyond. `shape = 0` gives `0` without drawing. -/
@[inline] def standardGammaDraw (shape : Float) : VariatesT m Float :=
  if shape == 1.0 then standardExponential.drawUnchecked
  else if shape == 0.0 then return 0.0
  else if shape < 1.0 then standardGammaSmall shape
  else
    let b := shape - 1.0 / 3.0
    marsagliaTsang b (1.0 / Float.sqrt (9 * b))

/-- The gamma distribution of shape `shape` and scale `1`, as NumPy's `Generator.standard_gamma`:
`← standardGamma 2` is `rng.standard_gamma(2)`. Invalid when `shape` is negative, `-0.0` included,
and, unlike in NumPy, when it is NaN or infinite. -/
@[inline] def standardGamma (shape : Float) : Distribution Float where
  check := do
    if signBitSet shape then throw "shape < 0"
    checkFinite "shape" shape
  draw := standardGammaDraw shape

/-- The gamma distribution of shape `shape` and scale `scale`, as NumPy's `Generator.gamma`:
`← gamma 2 3` is `rng.gamma(2, 3)`. Invalid when `shape` or `scale` is negative, `-0.0` included,
and, unlike in NumPy, when one of them is NaN or infinite. -/
@[inline] def gamma (shape : Float) (scale : Float := 1) : Distribution Float where
  check := do
    if signBitSet shape then throw "shape < 0"
    if signBitSet scale then throw "scale < 0"
    checkFinite "shape" shape
    checkFinite "scale" scale
  draw := do return scale * (← standardGammaDraw shape)

end Variates
