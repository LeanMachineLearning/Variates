/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import Numeric.NDArray.Basic
public import Numeric.NDArray.Broadcast
public import Variates.Distribution.Basic

/-!
# Arrays of draws

This file samples the arrays of the `Numeric` package, as the `size` argument of NumPy's samplers
does. Applied to a shape, a distribution gives the distribution of an array of that shape:
`normal 1 2 [2, 3]` draws what `rng.normal(1, 2, (2, 3))` draws, and `let a ← normal 1 2 [2, 3]`
samples it. The entries are drawn one after the other in row-major order, which is the order in
which NumPy fills an array, so the array holds what as many scalar draws would give.

Parameters that vary from entry to entry are arrays of distributions, which Numeric builds and
broadcasts: `each (NDArray.zipWith! uniform low high)` draws what `rng.uniform(low, high)` draws
for arrays `low` and `high`.

Everything about arrays is done by Numeric; this file only draws their entries.

## Main definitions

* `Distribution.iid`: the distribution of an array of independent draws; the instance
  `CoeFun (Distribution α) _` writes `d.iid s` as `d s`
* `Distribution.each`: the distribution of an array whose entries are drawn from the entries of an
  array of distributions, broadcast to a shape if one is given

## Implementation notes

The entries are drawn into a `Vector`, whose type carries its size, then copied into an array by
`NDArray.ofArray`. A `Float` entry is thus boxed once on its way to the `FloatArray` of the array,
and `NDArray.ofArray` computes a multi-index for each entry. A faster way to build an array from its
entries in row-major order would belong to Numeric.
-/

@[expose] public section

namespace Variates

open Numeric

/-- Distributions can be the entries of an array, through `Numeric`'s storage in an `Array`. -/
instance {α : Type} : Storage (Distribution α) := Storage.array (Distribution α)

namespace Distribution

variable {α : Type} [Storage α]

/-- The distribution of an array of shape `s` whose entries are independent draws of `d`, drawn in
row-major order: NumPy's `size` argument. The parameters of `d` are checked once, so an invalid
distribution throws even when `s` has no entry, as in NumPy. -/
@[inline] def iid (d : Distribution α) (s : Shape) : Distribution (NDArray α) where
  check := d.check
  draw := do
    let xs ← Vector.ofFnM fun (_ : Fin s.size) ↦ d.draw
    return .ofArray s xs.toArray xs.size_toArray

/-- A distribution applied to a shape is the distribution of an array of that shape:
`← normal 1 2 [2, 3]` is `rng.normal(1, 2, (2, 3))`. When the distribution takes a default
argument, the shape must come after it or the distribution be parenthesized:
`(uniformInt 6) [3]`. The array has its own check, `d.check`, and draws without checking again. -/
instance : CoeFun (Distribution α) (fun _ ↦ Shape → Distribution (NDArray α)) := ⟨iid⟩

/-- The distribution of the array whose entry at each index is drawn from the entry of `ds` there,
in row-major order, `ds` being first broadcast to `size` if it is given. This is how NumPy draws
from arrays of parameters: `each (NDArray.zipWith! uniform low high) size` draws what
`rng.uniform(low, high, size)` draws. A distribution with default arguments is passed as a
function of the others: `NDArray.zipWith! (normal · ·) loc scale`.

As in NumPy, the parameters are checked before the shapes, even when the array has no entry. The
messages are Variates' own: the check fails at the first entry of `ds` whose check fails, with the
message of that scalar distribution, then when `ds` does not broadcast to `size`. -/
def each (ds : NDArray (Distribution α)) (size : Option Shape := none) :
    Distribution (NDArray α) :=
  let checkEntries := ds.toArray.forM (·.check)
  let ofEntries (bs : NDArray (Distribution α)) : Distribution (NDArray α) :=
    { check := checkEntries
      draw := do
        let xs ← bs.toArray.toVector.mapM (·.draw)
        return .ofArray bs.shape xs.toArray (by simp) }
  match size with
  | none => ofEntries ds
  | some s =>
    match ds.broadcastTo? s with
    | some bs => ofEntries bs
    | none =>
      { check := checkEntries *> throw s!"shape mismatch: an array of shape {ds.shape} cannot be \
          broadcast to the size {s}"
        draw := pure default }

end Distribution

end Variates
