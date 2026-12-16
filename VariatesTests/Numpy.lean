/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
import Variates

/-!
# Tests against NumPy

Each expected value is what NumPy 2.5.5 draws from `numpy.random.default_rng(0)`, the floats being
compared through their bits, or the message of the error it raises.
-/

open Variates

/-- info: [4593697928905458753, 13817299636450051532, 4603943633965068397] -/
#guard_msgs in
#eval Id.run <| VariatesT.runWith 0 do
  return [(← standardNormal).toBits, (← standardNormal).toBits, (← standardNormal).toBits]

/-- info: [4604299501683979802, 4607270676298876618, 4581366103216777397] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [(← exponential).toBits, (← exponential).toBits, (← exponential).toBits]

/-- info: [850, 636, 511] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← uniformInt 1000, ← uniformInt 1000, ← uniformInt 1000]

/-- info: [320, 301, 305] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← binomial 1000 0.3, ← binomial 1000 0.3, ← binomial 1000 0.3]

/-- info: [3, 2, 1] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← binomial 10 0.3, ← binomial 10 0.3, ← binomial 10 0.3]

/-- info: [7, 8, 9] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← binomial 10 0.7, ← binomial 10 0.7, ← binomial 10 0.7]

/-- info: [680, 699, 695] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← binomial 1000 0.7, ← binomial 1000 0.7, ← binomial 1000 0.7]

/- `poisson` multiplies uniform draws below `10`, and uses PTRS from `10` on. -/
/-- info: [2, 0, 7] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← poisson 3, ← poisson 3, ← poisson 3]

/-- info: [32, 16, 32] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← poisson 30, ← poisson 30, ← poisson 30]

/-- info: [1000394, 997431, 1001003] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← poisson 1e6, ← poisson 1e6, ← poisson 1e6]

/- `geometric` walks up the cumulative distribution from `1 / 3` on, and inverts it below. -/
/-- info: [2, 1, 1] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← geometric 0.5, ← geometric 0.5, ← geometric 0.5]

/-- info: [7, 10, 1] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← geometric 0.1, ← geometric 0.1, ← geometric 0.1]

/-- info: [3, 1, 0] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← uniformBoundedInt (-5) 5, ← uniformBoundedInt (-5) 5, ← uniformBoundedInt (-5) 5]

/-- info: [9, 7, 5] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [← uniformInt 10 true, ← uniformInt 10 true, ← uniformInt 10 true]

/-- info: [4615988949053893180, 4613508535442752620, 4611962810948084558] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [(← uniform 2 5).toBits, (← uniform 2 5).toBits, (← uniform 2 5).toBits]

/-- info: [4608314895953748240, 4604802629147647258, 4612318425823598646] -/
#guard_msgs in
#eval VariatesT.runWith 0 do
  return [(← normal 1 2).toBits, (← normal 1 2).toBits, (← normal 1 2).toBits]

/-- info: ["high - low < 0", "high - low < 0", "high - low range exceeds valid bounds",
  "high - low range exceeds valid bounds", "high - low range exceeds valid bounds"] -/
#guard_msgs (whitespace := lax) in
#eval [(1.0, 0.0), (0.0, -0.0), (0.0, 1.0 / 0.0), (0.0 / 0.0, 1.0), (-1e308, 1e308)].mapM
  fun (low, high) ↦ do
    try return toString (← (uniform low high).runWith 0) catch e => return toString e

/- The mean ranges from `0` to `poissonLamMax`, whose draws are close to `2 ^ 63`. -/
/-- info: ["lam < 0 or lam is NaN", "lam < 0 or lam is NaN", "lam < 0 or lam is NaN",
  "lam value too large", "lam value too large", "lam value too large", "0", "0",
  "9223372007681083392"] -/
#guard_msgs (whitespace := lax) in
#eval [-1, 0.0 / 0.0, -1.0 / 0.0, 1e20, .ofBits (poissonLamMax.toBits + 1), 1.0 / 0.0, -0.0, 0,
    poissonLamMax].mapM fun lam ↦ do
  try return toString (← (poisson lam).runWith 0) catch e => return toString e

/- A tiny `p` gives the largest `int64_t`. -/
/-- info: ["p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs",
  "p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs",
  "p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs", "1",
  "9223372036854775807"] -/
#guard_msgs (whitespace := lax) in
#eval [0, -0.1, 1.5, 0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, 1, .ofBits 1].mapM fun p ↦ do
  try return toString (← (geometric p).runWith 0) catch e => return toString e
