/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import Variates.Distribution

/-!
# Uniform distributions on floats

## Main definitions

* `random`: the uniform distribution on `[0, 1)`, as NumPy's `Generator.random`
* `uniform`: the uniform distribution on `[low, high)`, as NumPy's `Generator.uniform`

## Implementation notes

`uniform` computes `low + (high - low) * u` with `Float.fma`, as NumPy does when the C compiler
contracts the expression into a fused multiply-add, which clang does on arm64. A NumPy built without
that contraction rounds twice and may differ in the last bit.

`uniform` rejects `low = high`, as `uniformBoundedInt` rejects an empty range, while NumPy accepts
it and draws `low`. The check comes after NumPy's own, so that NumPy's errors keep their messages.

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

/-- The uniform distribution on `[0, 1)`, as NumPy's `Generator.random`: `← random` is
`rng.random()`. -/
@[inline] def random : Distribution Float where
  draw := nextDouble

/-- The uniform distribution on `[low, high)`, as NumPy's `Generator.uniform`: `← uniform 2 5` is
`rng.uniform(2, 5)`. Invalid unless `low < high` and `high - low` is finite. -/
@[inline] def uniform (low high : Float) : Distribution Float where
  check := do
    let range := high - low
    if !range.isFinite then throw "high - low range exceeds valid bounds"
    if signBitSet range then throw "high - low < 0"
    if range == 0 then throw "low >= high"
  draw := do return Float.fma (← nextDouble) (high - low) low

end Variates
