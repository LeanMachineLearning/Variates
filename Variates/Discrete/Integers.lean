/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import Variates.Core.Bounded
public import Variates.Distribution

/-!
# Uniform distributions on integers

## Main definitions

* `uniformBoundedInt` / `uniformInt`: the uniform distribution on the integers of `[low, high)` or
  `[low, high]`, `low` being `0` for `uniformInt`, as NumPy's `Generator.integers`
* `uniformBoundedNat` / `uniformNat`: the same on `Nat`

## Implementation notes

The draws are `randBoundedUInt64`, shifted by `low`.

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

/-- The uniform distribution on the integers of `[low, high)`, or of `[low, high]` when `endpoint`
is set, as NumPy's `Generator.integers`: `← uniformBoundedInt (-5) 5` is `rng.integers(-5, 5)`.
Invalid when the range is empty or does not fit in `Int64`. -/
@[inline] def uniformBoundedInt (low high : Int) (endpoint : Bool := false) : Distribution Int :=
  let top := if endpoint then high else high - 1
  { check := do
      if low < Int64.minValue.toInt then throw "low is out of bounds for int64"
      if top > Int64.maxValue.toInt then throw "high is out of bounds for int64"
      if low > top then throw (if endpoint then "low > high" else "low >= high")
    draw := do return low + (← randBoundedUInt64 (top - low).toNat.toUInt64).toNat }

/-- The uniform distribution on the integers of `[0, high)`, or of `[0, high]` when `endpoint` is
set, as NumPy's `Generator.integers`: `← uniformInt 6` is `rng.integers(6)`. Invalid when the
range is empty or does not fit in `Int64`. -/
@[inline] def uniformInt (high : Int) (endpoint : Bool := false) : Distribution Int :=
  uniformBoundedInt 0 high endpoint

/-- The uniform distribution on the integers of `[low, high)`, or of `[low, high]` when `endpoint`
is set, as `uniformBoundedInt` on `Nat`. Invalid when the range is empty or does not fit in
`Int64`. -/
@[inline] def uniformBoundedNat (low high : Nat) (endpoint : Bool := false) : Distribution Nat :=
  Int.toNat <$> uniformBoundedInt low high endpoint

/-- The uniform distribution on the integers of `[0, high)`, or of `[0, high]` when `endpoint` is
set, as `uniformInt` on `Nat`. Invalid when the range is empty or does not fit in `Int64`. -/
@[inline] def uniformNat (high : Nat) (endpoint : Bool := false) : Distribution Nat :=
  uniformBoundedNat 0 high endpoint

end Variates
