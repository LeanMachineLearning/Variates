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

public import Variates.Continuous.Normal

/-!
# Cauchy distributions

## Main definitions

* `standardCauchy`: the standard Cauchy distribution, as NumPy's `Generator.standard_cauchy`

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

/-- The standard Cauchy distribution, as NumPy's `Generator.standard_cauchy`:
`← standardCauchy` is `rng.standard_cauchy()`. A draw is the ratio of two standard normal draws,
drawn in this order, as NumPy's `random_standard_cauchy`. -/
@[inline] def standardCauchy : Distribution Float :=
  (· / ·) <$> standardNormal <*> standardNormal

end Variates
