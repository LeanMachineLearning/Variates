/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

import Numeric
import Variates

/-!
# Programs compared with NumPy

`lake exe numpy-programs <program> <seed> <n>` runs a program with a generator seeded with `seed`.
`scripts/numpy_programs.py` holds the same programs written with NumPy.

* `integers`, `floats`, `binomials`, `counts` and `arrays` print each draw on its own line, the
  floats as their bits. `scripts/check_numpy.py` compares them with NumPy's.
* `reference` prints the bits of its result and its running time in nanoseconds.
  `scripts/bench_numpy.py` compares that time with NumPy's.
-/

open Numeric Variates

/-- `n` rounds of `uniformInt 1000`, `uniformBoundedInt (-5) 5 true` and `uniformInt (2 ^ 40)`. -/
def integers (n : Nat) : VariatesT IO Unit := do
  for _ in [:n] do
    IO.println (← uniformInt 1000)
    IO.println (← uniformBoundedInt (-5) 5 true)
    IO.println (← uniformInt (2 ^ 40))

/-- `n` rounds of `random`, `uniform (-3) 7`, `normal 1 2` and `exponential 0.5`. -/
def floats (n : Nat) : VariatesT IO Unit := do
  for _ in [:n] do
    IO.println (← random).toBits
    IO.println (← uniform (-3) 7).toBits
    IO.println (← normal 1 2).toBits
    IO.println (← exponential 0.5).toBits

/-- `n` rounds of `binomial k p` on five pairs `(k, p)`. -/
def binomials (n : Nat) : VariatesT IO Unit := do
  for _ in [:n] do
    for (k, p) in [(10, 0.3), (10, 0.7), (1000, 0.3), (1000, 0.7), (1, 0.5)] do
      IO.println (← binomial k p)

/-- `n` rounds of `poisson lam` on eight means, on both sides of `10` where NumPy changes
algorithm, then of `geometric p` on six parameters, on both sides of `1 / 3`. -/
def counts (n : Nat) : VariatesT IO Unit := do
  for _ in [:n] do
    for lam in [0, 0.5, 3, 9.99, 10, 30, 1e6, 1e15] do
      IO.println (← poisson lam)
    for p in [1, 0.5, 1 / 3, 0.2, 1e-3, 1e-12] do
      IO.println (← geometric p)

/-- `n` rounds of arrays: `uniform (-3) 7 [3]`, `normal 1 2 [2, 2]`, `standardExponential [2]`,
`(uniformInt 1000) [3]`, `binomial 10 0.3 [2]`, and two points of the box
`[0, 1) × [-1, 1) × [10, 20)` drawn with `Distribution.each`, each entry on its own line in
row-major order. -/
def arrays (n : Nat) : VariatesT IO Unit := do
  let box := NDArray.zipWith! uniform (.ofList1 [0, -1, 10]) (.ofList1 [1, 1, 20])
  for _ in [:n] do
    for x in (← uniform (-3) 7 [3]).toList do IO.println x.toBits
    for x in (← normal 1 2 [2, 2]).toList do IO.println x.toBits
    for x in (← standardExponential [2]).toList do IO.println x.toBits
    for x in (← (uniformInt 1000) [3]).toList do IO.println x
    for x in (← binomial 10 0.3 [2]).toList do IO.println x
    for x in (← Distribution.each box [2, 3]).toList do IO.println x.toBits

/-- The sum over `n` steps of `k * x + e * u`, with `k`, `x`, `e` and `u` drawn from
`binomial 20 0.3`, `standardNormal`, `exponential 2` and `uniform 0 1`. -/
def reference (n : Nat) : VariatesT IO Float := do
  let mut acc := 0.0
  for _ in [:n] do
    let k := (← binomial 20 0.3).toFloat
    let x ← standardNormal
    let e ← exponential 2
    let u ← uniform 0 1
    acc := acc + k * x + e * u
  return acc

/-- Run the program named by the first argument, with the seed and the number of rounds that
follow. -/
public def main (args : List String) : IO UInt32 := do
  match args with
  | [program, seed, n] =>
    let (seed, n) := (seed.toNat!, n.toNat!)
    match program with
    | "integers" => (integers n).runWith seed
    | "floats" => (floats n).runWith seed
    | "binomials" => (binomials n).runWith seed
    | "counts" => (counts n).runWith seed
    | "arrays" => (arrays n).runWith seed
    | "reference" =>
      let t0 ← IO.monoNanosNow
      let r ← (reference n).runWith seed
      let t1 ← IO.monoNanosNow
      IO.println s!"{r.toBits} {t1 - t0}"
    | _ =>
      IO.eprintln s!"unknown program {program}"
      return 1
    return 0
  | _ =>
    IO.eprintln
      "usage: numpy-programs (integers | floats | binomials | counts | arrays | reference) \
        <seed> <n>"
    return 1
