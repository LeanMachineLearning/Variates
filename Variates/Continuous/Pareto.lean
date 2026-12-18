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

public import FFI.Float
public import Variates.Continuous.Exponential

/-!
# Pareto distributions

## Main definitions

* `pareto`: the Pareto II, or Lomax, distribution, as NumPy's `Generator.pareto`

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

/-- The Pareto II, or Lomax, distribution of shape `a`, as NumPy's `Generator.pareto`:
`← pareto 3` is `rng.pareto(3)`. Its draws are those of the Pareto distribution of shape `a` and
minimum `1`, less `1`. A draw is `exp (e / a) - 1` for a standard exponential draw `e`, computed
with `Float.expm1`, as NumPy's `random_pareto`. Invalid unless `a > 0`, and, unlike in NumPy, when
`a` is NaN or infinite. -/
@[inline] def pareto (a : Float) : Distribution Float where
  check := do
    if a ≤ 0 then throw "a <= 0"
    checkFinite "a" a
  draw := do return Float.expm1 ((← standardExponential.draw) / a)

end Variates
