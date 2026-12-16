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

public import Variates.Distribution

/-!
# Poisson distributions

This file implements the two samplers behind NumPy's `Generator.poisson`: multiplying uniform draws
until their product no longer exceeds `exp (-lam)` when `lam < 10`, and Hörmann's transformed
rejection with squeeze, PTRS, beyond. `poissonDraw` chooses between them.

## Main definitions

* `poissonMult`: NumPy's `random_poisson_mult`
* `loggam`: NumPy's `random_loggam`, the logarithm of the gamma function
* `PTRS`, `PTRS.setup`, `PTRS.draw`: NumPy's `random_poisson_ptrs`
* `poissonDraw`: NumPy's `random_poisson`, which chooses between the two
* `poissonLamMax`: NumPy's `POISSON_LAM_MAX`, the largest valid mean
* `poisson`: the Poisson distribution, as NumPy's `Generator.poisson`

## Implementation notes

`PTRS.setup`, `PTRS.draw` and `loggam` call `Float.fma` where clang contracts NumPy's expressions
`a * b + c` into a fused multiply-add on arm64. The draws are integers, so the rounding matters only
when it moves a value across an integer, or across the bound of the acceptance test.

## References

* W. Hörmann, *The transformed rejection method for generating Poisson random variables*,
  Insurance: Mathematics and Economics 12 (1993), 39-45.
* S. Zhang and J. Jin, *Computation of Special Functions*, Wiley (1996).
* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>,
  and `POISSON_LAM_MAX`, in <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/_common.pyx>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-! ## Small means -/

/-- Multiply `prod` by uniform draws and count them while the product stays above `enlam`, as the
loop of `random_poisson_mult`. -/
partial def poissonMultLoop (enlam prod : Float) (x : Nat) : VariatesT m Nat := do
  let prod := prod * (← nextDouble)
  if prod > enlam then poissonMultLoop enlam prod (x + 1) else return x

/-- Sample the Poisson distribution of mean `lam` as NumPy's `random_poisson_mult`, used when
`lam < 10`: the number of uniform draws whose running product stays above `exp (-lam)`. -/
@[inline] def poissonMult (lam : Float) : VariatesT m Nat :=
  poissonMultLoop (Float.exp (-lam)) 1.0 0

/-! ## Large means -/

/-- The logarithm of the gamma function at `x > 0`, as NumPy's `random_loggam`, from Zhang and Jin's
SPECFUN. The asymptotic series is evaluated at `x + n`, where `n` is the integer part of `7 - x`
when `x < 7` and `0` otherwise, then brought back to `x` by `log Γ(y) = log Γ(y + 1) - log y`. -/
def loggam (x : Float) : Float := Id.run do
  if x == 1.0 || x == 2.0 then return 0.0
  let n := if x < 7.0 then Float.floor (7.0 - x) else 0.0
  let mut x0 := x + n
  let x2 := (1.0 / x0) * (1.0 / x0)
  -- NumPy's coefficients `a[0]` to `a[8]`, added by Horner's rule from `a[9]`. NumPy multiplies
  -- and adds in two statements, which clang does not fuse.
  let gl0 := [8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04,
    -5.952380952380952e-04, 8.417508417508418e-04, -1.917526917526918e-03, 6.410256410256410e-03,
    -2.955065359477124e-02, 1.796443723688307e-01].foldr (fun a gl0 ↦ gl0 * x2 + a)
    (-1.39243221690590e+00)
  let lg2pi := 1.8378770664093453
  let mut gl := Float.fma (x0 - 0.5) (Float.log x0) (Float.fma 0.5 lg2pi (gl0 / x0)) - x0
  for _ in [:n.toUInt64.toNat] do
    gl := gl - Float.log (x0 - 1.0)
    x0 := x0 - 1.0
  return gl

/-- The constants of `random_poisson_ptrs`, computed once by `PTRS.setup`. -/
structure PTRS where
  /-- The mean. -/
  lam : Float
  /-- The logarithm of the mean. -/
  loglam : Float
  /-- The parameter `a` of the hat function. -/
  a : Float
  /-- The parameter `b` of the hat function. -/
  b : Float
  /-- The area under the hat function, whose inverse is the acceptance rate. -/
  invalpha : Float
  /-- The bound under which `v` accepts the candidate at once, when `us ≥ 0.07`. -/
  vr : Float

/-- The constants of `random_poisson_ptrs`, used when `lam ≥ 10`. -/
@[inline] def PTRS.setup (lam : Float) : PTRS :=
  let b := Float.fma 2.53 (Float.sqrt lam) 0.931
  { lam, loglam := Float.log lam, a := Float.fma 0.02483 b (-0.059), b,
    invalpha := 1.1239 + 1.1328 / (b - 3.4), vr := 0.9277 - 3.6224 / (b - 2) }

/-- Draw a candidate from the hat function, and start over until one is accepted, as the loop of
`random_poisson_ptrs`. NumPy converts the candidate to `int64_t`, which saturates on arm64 as
`Float.toInt64` does. -/
partial def PTRS.draw (s : PTRS) : VariatesT m Nat := do
  let u := (← nextDouble) - 0.5
  let v ← nextDouble
  let us := 0.5 - Float.abs u
  let k := (Float.floor (Float.fma (2 * s.a / us + s.b) u s.lam + 0.43)).toInt64
  if us ≥ 0.07 && v ≤ s.vr then return k.toInt.toNat
  if k < 0 || (us < 0.013 && v > us) then return ← s.draw
  let kf := k.toFloat
  -- `v` can be zero: `log v` is then `-∞` and the candidate is accepted, as in NumPy. `us` is not
  -- zero here, since `u = -1 / 2` gives the candidate `-2 ^ 63`, rejected above.
  if Float.log v + Float.log s.invalpha - Float.log (s.a / (us * us) + s.b) ≤
      Float.fma kf s.loglam (-s.lam) - loggam (kf + 1) then
    return k.toInt.toNat
  s.draw

/-! ## The distribution -/

/-- Draw from the Poisson distribution of mean `lam`, for `lam ≥ 0`, as NumPy's `random_poisson`:
by `poissonMult` when `lam < 10` and by PTRS beyond. `lam = 0` gives `0` without drawing. -/
@[inline] def poissonDraw (lam : Float) : VariatesT m Nat :=
  if lam ≥ 10 then (PTRS.setup lam).draw
  else if lam == 0 then return 0
  else poissonMult lam

/-- NumPy's `POISSON_LAM_MAX`, the largest valid mean: `2 ^ 63` less ten standard deviations of the
Poisson distribution of that mean, so that the draws fit in an `int64_t`. -/
def poissonLamMax : Float := 9223372036854775808.0 - Float.sqrt 9223372036854775808.0 * 10

/-- The Poisson distribution of mean `lam`, as NumPy's `Generator.poisson`: `← poisson 3` is
`rng.poisson(3)`. Invalid unless `0 ≤ lam ≤ poissonLamMax`. -/
@[inline] def poisson (lam : Float := 1) : Distribution Nat where
  check := do
    unless lam ≥ 0 do throw "lam < 0 or lam is NaN"
    unless lam ≤ poissonLamMax do throw "lam value too large"
  draw := poissonDraw lam

end Variates
