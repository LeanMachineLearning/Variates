/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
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
