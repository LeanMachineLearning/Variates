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

public import Variates.Core.Monad

/-!
# Bounded integers

This file draws an unsigned integer uniformly in `[0, bound]` by Lemire's nearly divisionless
rejection method, as NumPy's `random_bounded_uint64` does. The distributions on integers, in
`Variates.Discrete.Integers`, shift these draws to their range.

## Main definitions

* `randLemireUInt32` / `randLemireUInt64`: Lemire's method on 32 and 64 bits
* `randBoundedUInt64`: the choice between them that NumPy makes for a given bound

## References

* D. Lemire, *Fast Random Integer Generation in an Interval*, ACM Transactions on Modeling and
  Computer Simulation 29 (1), 2019. <https://arxiv.org/abs/1805.10941>
* NumPy's samplers, in
  <https://github.com/numpy/numpy/blob/v2.5.5/numpy/random/src/distributions/distributions.c>
-/

@[expose] public section

namespace Variates

variable {m : Type → Type} [Monad m]

/-- Sample a `UInt32` uniformly in `[0, bound]` by Lemire's nearly divisionless rejection method,
as NumPy's `buffered_bounded_lemire_uint32`. -/
@[inline] def randLemireUInt32 (bound : UInt32) : VariatesT m UInt32 := do
  let rngExcl := bound + 1
  let prod := (← randUInt32).toUInt64 * rngExcl.toUInt64
  if prod.toUInt32 < rngExcl then
    let threshold := (0xFFFFFFFF - bound) % rngExcl
    let mut prod := prod
    while prod.toUInt32 < threshold do
      prod := (← randUInt32).toUInt64 * rngExcl.toUInt64
    return (prod >>> 32).toUInt32
  else
    return (prod >>> 32).toUInt32

/-- Sample a `UInt64` uniformly in `[0, bound]` by Lemire's method, as NumPy's
`bounded_lemire_uint64`. -/
@[inline] def randLemireUInt64 (bound : UInt64) : VariatesT m UInt64 := do
  let rngExcl := bound + 1
  let x ← randUInt64
  if x * rngExcl < rngExcl then
    let threshold := (0xFFFFFFFFFFFFFFFF - bound) % rngExcl
    let mut x := x
    while x * rngExcl < threshold do
      x ← randUInt64
    return PCG64.mulHi x rngExcl
  else
    return PCG64.mulHi x rngExcl

/-- Sample a `UInt64` uniformly in `[0, bound]`, as NumPy's `random_bounded_uint64` with Lemire's
rejection, where `bound` is called `rng`. -/
@[inline] def randBoundedUInt64 (bound : UInt64) : VariatesT m UInt64 := do
  if bound == 0 then return 0
  else if bound == 0xFFFFFFFF then return (← randUInt32).toUInt64
  else if bound < 0xFFFFFFFF then return (← randLemireUInt32 bound.toUInt32).toUInt64
  else if bound == 0xFFFFFFFFFFFFFFFF then randUInt64
  else randLemireUInt64 bound

end Variates
