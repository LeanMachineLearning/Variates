/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
import Numeric
import Variates

/-!
# Tests of arrays of draws against NumPy

Each expected value is what NumPy 2.5.5 draws from `numpy.random.default_rng(0)` with the `size`
argument or with arrays of parameters, the floats being compared through their bits. The errors are
raised where NumPy raises, but the messages for arrays of distributions are Variates' own, and a
NaN or infinite parameter, which NumPy accepts in `normal`, is rejected. The
scales and the widths are powers of two, so that `a + b * x` rounds alike with and without a fused
multiply-add, and the Poisson draws are far from the integers and from the bound of the acceptance
test: these values do not depend on how NumPy was built.
-/

open Numeric Variates

/-- The bits of the entries of `a`, in row-major order. -/
def bits (a : NDArray Float) : List UInt64 := a.toList.map Float.toBits

def low : NDArray Float := .ofList1 [0, -1, 10]
def high : NDArray Float := .ofList1 [1, 1, 18]

/-- info: ([2, 3],
 [4608314895953748240, 4604802629147647258, 4612318425823598646, 4608127275057060510,
  13813176955939602128, 4610439377509116147]) -/
#guard_msgs (whitespace := lax) in
#eval VariatesT.runWith (m := IO) 0 do
  let a ← normal 1 2 [2, 3]
  return (a.shape, bits a)

/-- info: [4593697928905458753, 13817299636450051532, 4603943633965068397, 4592223270719509744] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do return bits (← standardNormal [4])

/-- info: [850, 636, 511, 269, 307] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do return (← (uniformInt 1000) [5]).toList

/-- info: [3, 2, 1, 0, 4] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do return (← binomial 10 0.3 [5]).toList

/-- info: [2, 0, 7, 1, 4] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do return (← poisson 3 [5]).toList

/-- info: [4, 5, 1, 1, 3] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do return (← geometric 0.2 [5]).toList

/- One mean per column: `rng.poisson([0.5, 3, 30], (2, 3))`. `poisson` has a default argument, so
it is mapped as a function of its mean. -/
/-- info: [1, 0, 39, 1, 2, 37] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return (← Distribution.each ((NDArray.ofList1 [0.5, 3, 30]).map (poisson ·)) [2, 3]).toList

/- A box `[low, high)`: `rng.uniform(low, high)`. -/
/-- info: [4603912460380616784, 13825337964533551896, 4622003645936102622] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return bits (← Distribution.each (.zipWith! uniform low high))

/- Two points of the box: `rng.uniform(low, high, (2, 3))`. -/
/-- info: [4603912460380616784, 13825337964533551896, 4622003645936102622, 4580420988013710272,
  4603818594475390868, 4625563310288089601] -/
#guard_msgs (whitespace := lax) in
#eval VariatesT.runWith (m := IO) 0 do
  return bits (← Distribution.each (.zipWith! uniform low high) [2, 3])

/- A distribution built with `<$>` and `<*>`: `rng.normal(0, 1) + rng.normal(0, 1)`. -/
/-- info: 13797371521082601824 -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return (← (· + ·) <$> normal 0 1 <*> normal 0 1).toBits

/- An array takes from the stream what as many scalar draws would: `rng.normal(1, 2, 2)` then
`rng.normal(1, 2)`. -/
/-- info: [4608314895953748240, 4604802629147647258, 4612318425823598646] -/
#guard_msgs in
#eval VariatesT.runWith (m := IO) 0 do
  return bits (← normal 1 2 [2]) ++ [(← normal 1 2).toBits]

/- The parameters are checked even when the array has no entry, for one distribution and for an
array of distributions; they are checked entry by entry, before the shapes, NaN included; and an
array that does not broadcast to the size is rejected. -/
/-- info: ["scale < 0", "loc is NaN or infinite", "scale < 0", "loc is NaN or infinite",
  "high - low < 0", "high - low < 0",
  "shape mismatch: an array of shape [3] cannot be broadcast to the size [2, 2]"] -/
#guard_msgs (whitespace := lax) in
#eval [normal 0 (-1) [0], normal (0.0 / 0.0) 1 [0],
    Distribution.each (.zipWith! (normal · ·) (.ofList1 [0, 0, 0]) (.ofList1 [1, -1, 1])) [0, 3],
    Distribution.each (.zipWith! (normal · ·) (.ofList1 [0, 0.0 / 0.0, 0]) (.ofList1 [1, 1, 1])),
    Distribution.each (.zipWith! uniform high low),
    Distribution.each (.zipWith! uniform high low) [2, 2],
    Distribution.each (.zipWith! uniform low high) [2, 2]].mapM fun d ↦ do
  try return toString (← (d.sample.runWith 0 : IO (NDArray Float))) catch e => return toString e
