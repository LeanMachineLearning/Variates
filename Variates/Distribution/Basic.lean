/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import Variates.Core.Monad

/-!
# Distributions

This file provides `Distribution α`, a distribution on `α` given as a value: the check of its
parameters, and a pure draw from the generator. Every sampler of the library, `normal 1 2` or
`binomial 10 0.3`, is such a value. A `do` block of `VariatesT m`, for a monad `m` that throws
`IO.Error` such as `IO`, samples it directly, `let x ← normal 1 2`, as NumPy's `rng.normal(1, 2)`:
the parameters are checked once, then one value is drawn. `Distribution.drawUnchecked` draws in
any monad without the check. `Variates.Distribution.Array` turns a distribution into a distribution
on the arrays of the `Numeric` package, as NumPy's `size` argument.

## Main definitions

* `Distribution`: a distribution, as a check of its parameters and a draw
* `Distribution.sample`: check the parameters, throwing the error, then draw once; the instance
  `MonadLift Distribution (VariatesT m)` inserts it in `do` blocks
* `Distribution.drawUnchecked`: draw once in any monad, without the check
* the `Applicative` instance: `(fun z ↦ z * z) <$> standardNormal` and
  `(· + ·) <$> normal 0 1 <*> exponential 2` are distributions
* `signBitSet`: NumPy's test for a negative parameter
* `checkFinite`: reject a parameter that is NaN or infinite

## Implementation notes

The check is separate from the draw so that it runs once however many values are drawn, as in
NumPy, where an invalid parameter raises even when the requested array is empty. The draw is pure,
of type `VariatesT Id α`, so that `drawUnchecked` lifts it to any monad. `Distribution` is not a
monad: the check of a distribution cannot depend on a value drawn before it.
-/

@[expose] public section

namespace Variates

/-- A distribution on `α`: the check of its parameters, and how to draw one value once they are
valid. -/
structure Distribution (α : Type) where
  /-- The error for these parameters, if any: for the distributions of the library, the message of
  NumPy's error where NumPy raises one, and otherwise the message of `checkFinite` when a parameter
  is NaN or infinite. -/
  check : Except String Unit := .ok ()
  /-- Draw one value. Meaningful only when `check` succeeds. -/
  draw : VariatesT Id α

/-- Whether `x` has its sign bit set without being NaN, NumPy's test for a negative parameter. -/
@[inline] def signBitSet (x : Float) : Bool :=
  x.toBits - 0x8000000000000000 ≤ 0x7FF0000000000000

/-- Throw `"{name} is NaN or infinite"` unless `x` is finite. No parameter of the library is NaN or
infinite, while NumPy accepts such parameters in `normal` and `exponential`, and draws `nan` or
`inf` from them. Called after NumPy's own checks, so that NumPy's errors keep their messages. -/
@[inline] def checkFinite (name : String) (x : Float) : Except String Unit :=
  unless x.isFinite do throw s!"{name} is NaN or infinite"

namespace Distribution

variable {α : Type} {m : Type → Type} [Monad m]

/-- Draw one value of `d` in any monad, without checking its parameters: for instance
`← standardNormal.drawUnchecked` in `VariatesT Id`, where `← standardNormal` cannot throw. -/
@[inline] def drawUnchecked (d : Distribution α) : VariatesT m α :=
  modifyGet fun g ↦ (d.draw.run g).run

variable [MonadExceptOf IO.Error m]

/-- Throw the error of `d.check`, if any, as an `IO.userError`. -/
@[inline] def validate (d : Distribution α) : VariatesT m Unit :=
  match d.check with
  | .error e => throw (IO.userError e)
  | .ok () => pure ()

/-- Check the parameters of `d`, throwing the error of its check, then draw one value. -/
@[inline] def sample (d : Distribution α) : VariatesT m α := do
  d.validate
  d.drawUnchecked

/-- In a `do` block, `← d` samples `d`. -/
instance : MonadLift Distribution (VariatesT m) := ⟨sample⟩

/-- `f <$> d` draws `f x` for `x` drawn from `d`; `df <*> dx` checks and draws `df` then `dx`. -/
instance : Applicative Distribution where
  map f d := { check := d.check, draw := f <$> d.draw }
  pure x := { draw := pure x }
  seq df dx :=
    let dx := dx ()
    { check := df.check *> dx.check, draw := df.draw <*> dx.draw }

end Distribution

end Variates
