"""Process-wide lock for in-process FlyDSL compilation.

FlyDSL takes its compile target and compile-only mode from process environment
variables (``FLYDSL_GPU_ARCH``, ``COMPILE_ONLY``). The native ops and Inductor
both set them around a compile; every site that sets them must hold this lock,
or one thread's settings leak into another thread's compile.

It lives outside torch._inductor so the native ops can take it without
importing Inductor. Reentrant because ``_resolve_rocm_arch`` also takes it, so
a first arch lookup from inside a compile on the same thread cannot deadlock.
"""

import threading


FLYDSL_COMPILE_LOCK = threading.RLock()
