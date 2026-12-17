/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

/-!
# `log1p` and `expm1` for `Float`

This file binds `Float.log1p` and `Float.expm1` to the C99 functions `log1p` and `expm1`, which the
core library does not provide.
-/

public section

namespace Float

/--
Computes `log (1 + x)`, accurately even for `x` close to `0`, where `Float.log (1 + x)` loses
significant digits to the rounding of `1 + x`.

This function does not reduce in the kernel. It is implemented in compiled code by the C function
`log1p`.
-/
@[extern "log1p"] opaque log1p (x : Float) : Float

/--
Computes `exp x - 1`, accurately even for `x` close to `0`, where `Float.exp x - 1` loses
significant digits to the cancellation.

This function does not reduce in the kernel. It is implemented in compiled code by the C function
`expm1`.
-/
@[extern "expm1"] opaque expm1 (x : Float) : Float

end Float
