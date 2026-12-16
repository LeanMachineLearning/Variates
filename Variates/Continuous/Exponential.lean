/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import FFI.Float
public import Variates.Core.Ziggurat.Sampler
public import Variates.Core.Ziggurat.Tables
public import Variates.Distribution.Basic

/-!
# Exponential distributions

## Main definitions

* `standardExponential`: the exponential distribution of mean `1`, as NumPy's
  `Generator.standard_exponential`
* `exponential`: the exponential distribution of mean `scale`, as NumPy's `Generator.exponential`

## Implementation notes

`standardExponential` is NumPy's ziggurat, `ziggurat` with the tables `Ziggurat.ke`,
`Ziggurat.we` and `Ziggurat.fe`.

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

/-- The exponential distribution of mean `1`, as NumPy's `Generator.standard_exponential`:
`← standardExponential` is `rng.standard_exponential()`. A draw is NumPy's
`random_standard_exponential`: the 64-bit output is first shifted by three, then gives the strip in
its low byte and a 53-bit abscissa; the tail is the exponential's own, memoryless, so one draw
beyond `Ziggurat.expR` suffices. -/
@[inline] def standardExponential : Distribution Float where
  draw :=
    ziggurat Ziggurat.ke Ziggurat.we Ziggurat.fe
      (fun r ↦
        let r := r >>> 3
        ((r &&& 0xFF).toNat, r >>> 8, false))
      (fun x ↦ Float.exp (-x))
      (fun _ ↦ do return Ziggurat.expR - Float.log1p (-(← nextDouble)))

/-- The exponential distribution of mean `scale`, as NumPy's `Generator.exponential`:
`← exponential 2` is `rng.exponential(2)`. Invalid when `scale` is negative, `-0.0` included, and,
unlike in NumPy, when it is NaN or infinite. -/
@[inline] def exponential (scale : Float := 1) : Distribution Float where
  check := do
    if signBitSet scale then throw "scale < 0"
    checkFinite "scale" scale
  draw := do return scale * (← standardExponential.draw)

end Variates
