/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
import Variates

/-!
# Tests against NumPy

Each expected value is what NumPy 2.5.5 draws from `numpy.random.default_rng(0)`, unless a test
says otherwise, the floats being compared through their bits, or the message of the error it
raises. Where NumPy accepts a parameter that Variates rejects, NaN or infinite, or `low = high` in
`uniform`, the message is Variates' own. The
distributions are sampled in `VariatesT IO`, written `(m := IO)` where nothing else fixes the
monad.
-/

open Variates

/-- info: [4593697928905458753, 13817299636450051532, 4603943633965068397] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← standardNormal).toBits, (← standardNormal).toBits, (← standardNormal).toBits]

/-- info: [4604299501683979802, 4607270676298876618, 4581366103216777397] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← exponential).toBits, (← exponential).toBits, (← exponential).toBits]

/-- info: [850, 636, 511] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← uniformInt 1000, ← uniformInt 1000, ← uniformInt 1000]

/-- info: [320, 301, 305] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← binomial 1000 0.3, ← binomial 1000 0.3, ← binomial 1000 0.3]

/-- info: [3, 2, 1] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← binomial 10 0.3, ← binomial 10 0.3, ← binomial 10 0.3]

/-- info: [7, 8, 9] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← binomial 10 0.7, ← binomial 10 0.7, ← binomial 10 0.7]

/-- info: [680, 699, 695] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← binomial 1000 0.7, ← binomial 1000 0.7, ← binomial 1000 0.7]

/- `poisson` multiplies uniform draws below `10`, and uses PTRS from `10` on. -/
/-- info: [2, 0, 7] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← poisson 3, ← poisson 3, ← poisson 3]

/-- info: [32, 16, 32] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← poisson 30, ← poisson 30, ← poisson 30]

/-- info: [1000394, 997431, 1001003] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← poisson 1e6, ← poisson 1e6, ← poisson 1e6]

/- `geometric` walks up the cumulative distribution from `1 / 3` on, and inverts it below. -/
/-- info: [2, 1, 1] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← geometric 0.5, ← geometric 0.5, ← geometric 0.5]

/-- info: [7, 10, 1] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← geometric 0.1, ← geometric 0.1, ← geometric 0.1]

/-- info: [3, 1, 0] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← uniformBoundedInt (-5) 5, ← uniformBoundedInt (-5) 5, ← uniformBoundedInt (-5) 5]

/-- info: [9, 7, 5] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [← uniformInt 10 true, ← uniformInt 10 true, ← uniformInt 10 true]

/-- info: [4615988949053893180, 4613508535442752620, 4611962810948084558] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← uniform 2 5).toBits, (← uniform 2 5).toBits, (← uniform 2 5).toBits]

/-- info: [4608314895953748240, 4604802629147647258, 4612318425823598646] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← normal 1 2).toBits, (← normal 1 2).toBits, (← normal 1 2).toBits]

/- `standardGamma` uses a rejection loop on uniform and exponential draws below `1`, and the method
of Marsaglia and Tsang above. -/
/-- info: [4601519877635989282, 4565385058186578607, 4607047331658398039] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← standardGamma 0.5).toBits, (← standardGamma 0.5).toBits,
    (← standardGamma 0.5).toBits]

/-- info: [4612490036868382085, 4614506771663149585, 4609298941387762951] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← standardGamma 2.5).toBits, (← standardGamma 2.5).toBits,
    (← standardGamma 2.5).toBits]

/-- info: [4617881767029583850, 4620595370137517828, 4614386093535184472] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← gamma 2 3).toBits, (← gamma 2 3).toBits, (← gamma 2 3).toBits]

/- `beta` uses Jöhnk's algorithm when both parameters are at most `1`, through logarithms when a
power underflows, as with `beta 1e-3 2e-3`, and two gamma draws otherwise. -/
/-- info: [4605812343774384042, 4605921947092388271, 4601036237636962073] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← beta 0.5 0.5).toBits, (← beta 0.5 0.5).toBits, (← beta 0.5 0.5).toBits]

/-- info: [4607182418800017408, 0, 3560438843598144700] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← beta 1e-3 2e-3).toBits, (← beta 1e-3 2e-3).toBits, (← beta 1e-3 2e-3).toBits]

/- The gamma draws fuse `1 + c * x` and the bounds of the method of Marsaglia and Tsang into fused
multiply-adds, as NumPy does on macOS arm64. Without them, the third draw would be
`4596716550641867904`. -/
/-- info: [4597402601043852859, 4593057736648020377, 4596716550641867907] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← beta 2 5).toBits, (← beta 2 5).toBits, (← beta 2 5).toBits]

/-- info: [13830119818571617617, 4618559717161413613, 13832722519139535948] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← standardCauchy).toBits, (← standardCauchy).toBits, (← standardCauchy).toBits]

/-- info: [4598254180038140163, 4600963108393292735, 4574287047487775150] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return [(← pareto 3).toBits, (← pareto 3).toBits, (← pareto 3).toBits]

/- NumPy accepts `low = high` and draws `low`, while Variates rejects it. -/
/-- info: ["high - low < 0", "high - low < 0", "high - low range exceeds valid bounds",
  "high - low range exceeds valid bounds", "high - low range exceeds valid bounds", "low >= high",
  "low >= high", "0.000000"] -/
#guard_msgs (whitespace := lax) in
#eval [(1.0, 0.0), (0.0, -0.0), (0.0, 1.0 / 0.0), (0.0 / 0.0, 1.0), (-1e308, 1e308), (1.0, 1.0),
    (-0.0, 0.0), (0.0, .ofBits 1)].mapM
  fun (low, high) ↦ do
    try return toString (← (uniform low high).sample.runWith 0) catch e => return toString e

/-- info: ["p < 0, p > 1 or p is NaN", "p < 0, p > 1 or p is NaN", "p < 0, p > 1 or p is NaN",
  "p < 0, p > 1 or p is NaN", "p < 0, p > 1 or p is NaN", "0"] -/
#guard_msgs (whitespace := lax) in
#eval [-0.1, 1.5, 0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, -0.0].mapM fun p ↦ do
  try return toString (← (binomial 10 p).sample.runWith 0) catch e => return toString e

/- The mean ranges from `0` to `poissonLamMax`, whose draws are close to `2 ^ 63`. -/
/-- info: ["lam < 0 or lam is NaN", "lam < 0 or lam is NaN", "lam < 0 or lam is NaN",
  "lam value too large", "lam value too large", "lam value too large", "0", "0",
  "9223372007681083392"] -/
#guard_msgs (whitespace := lax) in
#eval [-1, 0.0 / 0.0, -1.0 / 0.0, 1e20, .ofBits (poissonLamMax.toBits + 1), 1.0 / 0.0, -0.0, 0,
    poissonLamMax].mapM fun lam ↦ do
  try return toString (← (poisson lam).sample.runWith 0) catch e => return toString e

/- A tiny `p` gives the largest `int64_t`. -/
/-- info: ["p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs",
  "p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs",
  "p <= 0, p > 1 or p contains NaNs", "p <= 0, p > 1 or p contains NaNs", "1",
  "9223372036854775807"] -/
#guard_msgs (whitespace := lax) in
#eval [0, -0.1, 1.5, 0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0, 1, .ofBits 1].mapM fun p ↦ do
  try return toString (← (geometric p).sample.runWith 0) catch e => return toString e

/- From this generator, `nextDouble` draws `1 - 2 ^ (-53)`, its largest value. With `p = 0.7`, the
cumulative sum of NumPy's `random_geometric_search` stops at `1 - 3 * 2 ^ (-53)` after `31` trials,
and NumPy loops forever, while `geometric` returns `32`. -/
/-- info: (true, 32) -/
#guard_msgs in
#eval do
  let g : PCG64 :=
    { stateHi := 0x88f084594a3f7bcb, stateLo := 0xcea86e9f1d22a6e6, incHi := 0, incLo := 1 }
  return (g.uniform.1 == 1 - (2 : Float) ^ (-53 : Float),
    ← (StateT.run' (geometric 0.7).sample (ULift.up g) : IO Nat))

/- NumPy's reference build, on macOS arm64, fuses `a * b + c` into a fused multiply-add within an
expression, and so does `binomial`. With the seed `528414`, the 426th draw of this binomial is
`1922839167454475` there, while a NumPy built without fused multiply-adds draws
`1922839167454476`. -/
/-- info: (true, 1922839167454475) -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 528414 do
  let p : Float := 0.412119392939301
  let mut x := 0
  for _ in [:426] do x ← binomial 4665733526348765 p
  return (p.toBits == 4601095702895800284, x)

/- NumPy accepts NaN and infinite parameters in `normal` and `exponential`, and draws `nan` or
`inf` from them. Variates rejects them, after NumPy's own checks. -/
/-- info: ["loc is NaN or infinite", "loc is NaN or infinite", "scale is NaN or infinite",
  "scale is NaN or infinite", "scale < 0", "scale < 0", "loc is NaN or infinite",
  "var is NaN or infinite", "var is NaN or infinite", "var < 0", "scale is NaN or infinite",
  "scale is NaN or infinite", "scale < 0"] -/
#guard_msgs (whitespace := lax) in
#eval [normal (0.0 / 0.0) 1, normal (-1.0 / 0.0) 1, normal 0 (0.0 / 0.0), normal 0 (1.0 / 0.0),
    normal 0 (-1.0 / 0.0), normal (0.0 / 0.0) (-1), normalOfVariance (1.0 / 0.0) 1,
    normalOfVariance 0 (0.0 / 0.0), normalOfVariance 0 (1.0 / 0.0),
    normalOfVariance 0 (-1.0 / 0.0), exponential (0.0 / 0.0), exponential (1.0 / 0.0),
    exponential (-1.0 / 0.0)].mapM fun d ↦ do
  try return toString (← d.sample.runWith 0) catch e => return toString e

/- NumPy accepts NaN and infinite parameters in `standardGamma`, `gamma`, `beta` and `pareto`, and
draws `nan`, `inf` or `0` from them. Variates rejects them, after NumPy's own checks. A shape of `0`
gives `0`, and parameters of `beta` both below `3e-103` give `0` or `1`. -/
/-- info: ["shape < 0", "shape < 0", "shape is NaN or infinite", "shape is NaN or infinite",
  "0.000000", "scale < 0", "scale < 0", "scale is NaN or infinite", "a <= 0", "b <= 0", "b <= 0",
  "a is NaN or infinite", "b is NaN or infinite", "0.000000", "a <= 0", "a <= 0",
  "a is NaN or infinite", "a is NaN or infinite"] -/
#guard_msgs (whitespace := lax) in
#eval [standardGamma (-1), standardGamma (-0.0), standardGamma (0.0 / 0.0),
    standardGamma (1.0 / 0.0), standardGamma 0, gamma 2 (-0.0), gamma (0.0 / 0.0) (-1),
    gamma 2 (1.0 / 0.0), beta 0 1, beta 1 (-0.0), beta (0.0 / 0.0) 0, beta (1.0 / 0.0) 1,
    beta 1 (0.0 / 0.0), beta 1e-200 2e-200, pareto 0, pareto (-1.0 / 0.0), pareto (0.0 / 0.0),
    pareto (1.0 / 0.0)].mapM fun d ↦ do
  try return toString (← d.sample.runWith 0) catch e => return toString e
