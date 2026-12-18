/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

/-!
# `expm1` for `Float`

This file binds `Float.expm1` to the C99 function `expm1`, which the core library does not provide.
-/

public section

namespace Float

/--
Computes `exp x - 1`, accurately even for `x` close to `0`, where `Float.exp x - 1` loses
significant digits to the cancellation.

This function does not reduce in the kernel. It is implemented in compiled code by the C function
`expm1`.
-/
@[extern "expm1"] opaque expm1 (x : Float) : Float

end Float
