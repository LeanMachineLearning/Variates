/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré

This file contains code translated to Lean from NumPy 2.5.5 and modified. The original code is in
`numpy/random/src/distributions/distributions.c`, which these notices cover:
Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
Copyright (c) 2019 Kevin Sheppard. All rights reserved.
The ziggurat methods of NumPy are derived from Julia, with the notice:
Copyright (c) 2009-2019: Jeff Bezanson, Stefan Karpinski, Viral B. Shah, and other contributors
NumPy is released under the BSD 3-Clause license and Julia under the MIT license. Both licenses are
reproduced in the file LICENSES/NumPy.md.
-/
module

public import FFI.Float
public import Variates.Core.Ziggurat.Sampler
public import Variates.Core.Ziggurat.Tables
public import Variates.Distribution

/-!
# Normal distributions

## Main definitions

* `normalTail`: the tail beyond `Ziggurat.norR`, by Marsaglia's method
* `standardNormal`: the standard normal distribution, as NumPy's `Generator.standard_normal`
* `normal` / `normalOfVariance`: the normal distribution of given mean and standard deviation, as
  NumPy's `Generator.normal`, or of given mean and variance

## Implementation notes

`standardNormal` is NumPy's ziggurat, `ziggurat` with the tables `Ziggurat.ki`, `Ziggurat.wi` and
`Ziggurat.fi`. `normal` computes `loc + scale * z` with `Float.fma`, as NumPy does when the C
compiler contracts the expression into a fused multiply-add, which clang does on arm64.

## References

* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-- Sample the tail of the standard normal beyond `Ziggurat.norR`, as the `idx == 0` branch of
NumPy's `random_standard_normal`: draw from an exponential tail until the pair of draws falls under
the normal density, which is Marsaglia's method for the tail. `negate` carries the sign NumPy reads
off the integer already drawn, which the loop does not redraw. -/
partial def normalTail (negate : Bool) : VariatesT m Float := do
  let xx := -Ziggurat.norInvR * Float.log1p (-(← nextDouble))
  let yy := -Float.log1p (-(← nextDouble))
  if yy + yy > xx * xx then
    return if negate then -(Ziggurat.norR + xx) else Ziggurat.norR + xx
  normalTail negate

/-- The standard normal distribution, as NumPy's `Generator.standard_normal`: `← standardNormal`
is `rng.standard_normal()`. A draw is NumPy's `random_standard_normal`: the 64-bit output gives the
strip in its low byte, then the sign, then a 52-bit abscissa; the tail takes its sign from a further
bit of that same abscissa, as NumPy does. -/
@[inline] def standardNormal : Distribution Float where
  draw :=
    ziggurat Ziggurat.ki Ziggurat.wi Ziggurat.fi
      (fun r ↦
        let idx := (r &&& 0xFF).toNat
        let r := r >>> 8
        (idx, (r >>> 1) &&& 0x000FFFFFFFFFFFFF, (r &&& 1) == 1))
      (fun x ↦ Float.exp ((-0.5) * x * x))
      (fun rabs ↦ normalTail (((rabs >>> 8) &&& 1) == 1))

/-- The normal distribution of mean `loc` and standard deviation `scale`, as NumPy's
`Generator.normal`: `← normal 1 2` is `rng.normal(1, 2)`. Invalid when `scale` is negative, `-0.0`
included, and, unlike in NumPy, when `loc` or `scale` is NaN or infinite. -/
@[inline] def normal (loc : Float := 0) (scale : Float := 1) : Distribution Float where
  check := do
    if signBitSet scale then throw "scale < 0"
    checkFinite "loc" loc
    checkFinite "scale" scale
  draw := do return Float.fma scale (← standardNormal.draw) loc

/-- The normal distribution of mean `loc` and variance `var`, that is
`normal loc (Float.sqrt var)`. Invalid when `var` is negative, `-0.0` included, and when `loc` or
`var` is NaN or infinite. -/
@[inline] def normalOfVariance (loc : Float := 0) (var : Float := 1) : Distribution Float where
  check := do
    if signBitSet var then throw "var < 0"
    checkFinite "loc" loc
    checkFinite "var" var
  draw := (normal loc (Float.sqrt var)).draw

end Variates
