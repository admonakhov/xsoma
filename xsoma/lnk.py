"""Own CUDA kernels for the normalized layers of the imagined rollout and of the world-model fits.

A normalized layer is a = act(RMSNorm(u + bias) * gain) with u = the output of its matrix product. XLA runs it as a chain of kernels in
each direction. Here it is ONE kernel per direction, from the output of the matrix product to the input of the next one:
  xs_ln_fwd  in : u (B, N) bf16, bias, gain (N)            out: a (B, N) bf16
  xs_ln_bwd  in : da (B, N) bf16, u, bias, gain            out: dh (B, N) bf16 = the cotangent of u, scr (B, 2, N) with every row's part
                                                                of the gain's gradient in [:, 0]
The backward kernel computes the row statistics again from u, so a rollout stores nothing but u.
One thread block serves one row, one thread a few neighboring columns. The kernel text is written here, compiled by NVRTC through
native/xtk.cpp and registered so that XLA can record the launches into its CUDA graphs (tailk.register_kernel).
"""

from __future__ import annotations

import ctypes
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

F32, BF16 = jnp.float32, jnp.bfloat16
WIDTHS = (512, 384, 256, 128)  # the layer widths that have kernels
KINDS = (("silu", 1e-5), ("elu", 1e-6))  # (activation, epsilon): the world model's and the policy's layers
_LIB = _ERR = None


def _columns(n: int) -> int:
    """Columns per thread. A block has n / columns threads, one or two warps."""
    return 8 if n == 512 else n // 32


_HEAD = r"""
typedef unsigned short u16; typedef unsigned int u32;
__device__ __forceinline__ u16 f2bf_val(float f) {  // round to nearest even, as XLA's convert
#if __CUDA_ARCH__ >= 800
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
  return r;
#else
  u32 x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (u16)((x >> 31) ? 0xffc0u : 0x7fc0u);
  x += 0x7fffu + ((x >> 16) & 1u);
  return (u16)(x >> 16);
#endif
}
__device__ __forceinline__ void ld_bf16x8(const u16* __restrict__ p, float out[8]) {
  const uint4 v = *(const uint4*)p;
  out[0] = __uint_as_float((v.x & 0xffffu) << 16); out[1] = __uint_as_float((v.x >> 16) << 16);
  out[2] = __uint_as_float((v.y & 0xffffu) << 16); out[3] = __uint_as_float((v.y >> 16) << 16);
  out[4] = __uint_as_float((v.z & 0xffffu) << 16); out[5] = __uint_as_float((v.z >> 16) << 16);
  out[6] = __uint_as_float((v.w & 0xffffu) << 16); out[7] = __uint_as_float((v.w >> 16) << 16);
}
__device__ __forceinline__ void st_bf16x8(u16* __restrict__ p, const float in[8]) {
  uint4 v;
  v.x = (u32)f2bf_val(in[0]) | ((u32)f2bf_val(in[1]) << 16);
  v.y = (u32)f2bf_val(in[2]) | ((u32)f2bf_val(in[3]) << 16);
  v.z = (u32)f2bf_val(in[4]) | ((u32)f2bf_val(in[5]) << 16);
  v.w = (u32)f2bf_val(in[6]) | ((u32)f2bf_val(in[7]) << 16);
  *(uint4*)p = v;
}
__device__ __forceinline__ void ld_f32x8(const float* __restrict__ p, float out[8]) {
  const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
__device__ __forceinline__ void st_f32x8(float* __restrict__ p, const float in[8]) {
  float4 a = {in[0], in[1], in[2], in[3]}, b = {in[4], in[5], in[6], in[7]};
  *(float4*)p = a;
  *(float4*)(p + 4) = b;
}
__device__ __forceinline__ void ld_bf16x4(const u16* __restrict__ p, float out[4]) {
  const uint2 v = *(const uint2*)p;
  out[0] = __uint_as_float((v.x & 0xffffu) << 16); out[1] = __uint_as_float((v.x >> 16) << 16);
  out[2] = __uint_as_float((v.y & 0xffffu) << 16); out[3] = __uint_as_float((v.y >> 16) << 16);
}
__device__ __forceinline__ void st_bf16x4(u16* __restrict__ p, const float in[4]) {
  uint2 v;
  v.x = (u32)f2bf_val(in[0]) | ((u32)f2bf_val(in[1]) << 16);
  v.y = (u32)f2bf_val(in[2]) | ((u32)f2bf_val(in[3]) << 16);
  *(uint2*)p = v;
}
__device__ __forceinline__ void ld_f32x4(const float* __restrict__ p, float out[4]) {
  const float4 a = *(const float4*)p;
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
}
__device__ __forceinline__ void st_f32x4(float* __restrict__ p, const float in[4]) {
  float4 a = {in[0], in[1], in[2], in[3]};
  *(float4*)p = a;
}
__device__ __forceinline__ float wsum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8); v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 1); return v;
}
__device__ __forceinline__ float act_silu(float y) { return y * __fdividef(1.0f, 1.0f + __expf(-y)); }
__device__ __forceinline__ float dact_silu(float y) {
  const float s = __fdividef(1.0f, 1.0f + __expf(-y));
  return s * (1.0f + y * (1.0f - s));
}
__device__ __forceinline__ float act_elu(float y) { return y > 0.0f ? y : (__expf(y) - 1.0f); }
__device__ __forceinline__ float dact_elu(float y) { return y > 0.0f ? 1.0f : __expf(y); }
// the sum of one value per thread over the thread block (= one row): within the warps, then over the warps' sums in shared memory
#define ROW_SUM_1(v, sh) { v = wsum(v); }
#define ROW_SUM_2(v, sh) { v = wsum(v); if ((tid & 31) == 0) sh[tid >> 5] = v; __syncthreads(); v = 0.f; for (int w_ = 0; w_ < 2; ++w_) v += sh[w_]; }
"""

_FWD = r"""
extern "C" __global__ void rms_fwd_@K@(const u16* __restrict__ u, const float* __restrict__ bd, const float* __restrict__ g, const float* __restrict__,
    u16* __restrict__ a) {
  @SHARED@
  const int tid = threadIdx.x, col0 = tid * @CPT@;
  const float invn = 1.0f / (float)(@N@);
  float bj[@CPT@], gj[@CPT@], h[@CPT@], ov[@CPT@];
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) { ld_f32x@V@(bd + col0 + v, bj + v); ld_f32x@V@(g + col0 + v, gj + v); }
  const size_t base = (size_t)blockIdx.x * @N@ + col0;
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) ld_bf16x@V@(u + base + v, h + v);
  float t = 0.f;
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c] * h[c]; }
  ROW_SUM_@NW@(t, s0)
  const float rs = rsqrtf(t * invn + @EPS@);
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) ov[c] = act_@ACT@(h[c] * rs * gj[c]);
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) st_bf16x@V@(a + base + v, ov + v);
}
"""

_BWD = r"""
extern "C" __global__ void rms_bwd_@K@(const u16* __restrict__ da, const u16* __restrict__ u, const float* __restrict__ bd,
    const float* __restrict__ g, const float* __restrict__, u16* __restrict__ dh, float* __restrict__ scr) {
  @SHARED@
  const int tid = threadIdx.x, col0 = tid * @CPT@;
  const float invn = 1.0f / (float)(@N@);
  float bj[@CPT@], gj[@CPT@], h[@CPT@], dz[@CPT@], dv[@CPT@], ov[@CPT@];
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) { ld_f32x@V@(bd + col0 + v, bj + v); ld_f32x@V@(g + col0 + v, gj + v); }
  const size_t base = (size_t)blockIdx.x * @N@ + col0;
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) { ld_bf16x@V@(u + base + v, h + v); ld_bf16x@V@(da + base + v, dv + v); }
  float t = 0.f;
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) { h[c] += bj[c]; t += h[c] * h[c]; }
  ROW_SUM_@NW@(t, s0)
  const float rs = rsqrtf(t * invn + @EPS@);
  float t2 = 0.f;
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) {
    const float xh = h[c] * rs;
    dz[c] = dv[c] * dact_@ACT@(xh * gj[c]);
    const float dx = dz[c] * gj[c];
    h[c] = xh; t2 += dx * xh;
  }
  ROW_SUM_@NW@(t2, s1)
  const float m2 = t2 * invn;
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) ov[c] = rs * (dz[c] * gj[c] - h[c] * m2);
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) st_bf16x@V@(dh + base + v, ov + v);
#if @GAIN@
  #pragma unroll
  for (int c = 0; c < @CPT@; ++c) dz[c] *= h[c];
  #pragma unroll
  for (int v = 0; v < @CPT@; v += @V@) st_f32x@V@(scr + (size_t)blockIdx.x * 2 * @N@ + col0 + v, dz + v);
#endif
}
"""


def _number(kind: str, eps: float, gain: bool, n: int):
    """The number of the kernel pair for an activation, epsilon and width, with or without the gain's gradient. None: there is none."""
    for i, (k, e) in enumerate(KINDS):
        if k == kind and abs(e - float(eps)) < 1e-12 and n in WIDTHS:
            return (WIDTHS.index(n) * len(KINDS) + i) * 2 + int(gain)
    return None


def c_text() -> str:
    """The CUDA C text of all kernels."""
    parts = [_HEAD]
    for n in WIDTHS:
        cpt = _columns(n)
        warps = n // cpt // 32
        for kind, eps in KINDS:
            for gain in (False, True):
                rep = {"@K@": _number(kind, eps, gain, n), "@N@": n, "@CPT@": cpt, "@V@": 8 if cpt % 8 == 0 else 4, "@NW@": warps, "@ACT@": kind, "@EPS@": repr(eps) + "f",
                       "@GAIN@": int(gain), "@SHARED@": "__shared__ float s0[2], s1[2];" if warps > 1 else ""}  # fmt: skip
                for text in (_FWD, _BWD):
                    for a, b in rep.items():
                        text = text.replace(a, str(b))
                    parts.append(text)
    return "".join(parts)


def _load():
    global _LIB, _ERR
    if _LIB is not None or _ERR is not None:
        return
    lib = None
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        from . import tailk

        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "bin", "libxtk.so"))
        lib.xtk_set_layer_source.argtypes = [ctypes.c_char_p]
        lib.xtk_last_error.restype = ctypes.c_char_p
        lib.xtk_set_layer_source(c_text().encode())
        for name, function in (("xs_ln_fwd", lib.XtkLnFwd), ("xs_ln_bwd", lib.XtkLnBwd)):
            tailk.register_kernel(name, ctypes.cast(function, ctypes.c_void_p).value)
        # Compile now and load the kernels on every GPU, in a program too small for a CUDA graph. This runs WHILE A TRAINING PROGRAM IS
        # TRACED: without ensure_compile_time_eval the small program would only become a part of that trace.
        kid = _number(*KINDS[0], True, 512)
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                u, v = jax.device_put(jnp.zeros((2, 512), BF16), dev), jax.device_put(jnp.ones((512,), F32), dev)
                jax.block_until_ready(jax.jit(lambda u, v: _bwd(kid, True, _fwd(kid, u, v, v, v), u, v, v, v))(u, v))
        _LIB = lib
    except Exception as e:  # noqa: BLE001
        _ERR = repr(e) + ((" | " + lib.xtk_last_error().decode(errors="replace")) if lib is not None else "")


def available() -> bool:
    _load()
    return _LIB is not None


def why_not() -> str:
    return _ERR or "available"


def ok(kind, eps, n) -> bool:
    """Is there a kernel for a layer of width n with this activation and epsilon?"""
    if _number(kind, eps, False, n) is None:
        return False
    if not available():
        raise RuntimeError("native/bin/libxtk.so is needed on a GPU (bash native/build_xtk.sh): " + why_not())
    return True


def _threads(n: int):
    return np.int32(n // _columns(n))


def _fwd(kid, u, b, g, lb):
    return jax.ffi.ffi_call("xs_ln_fwd", jax.ShapeDtypeStruct(u.shape, BF16))(u, b, g, lb, kid=np.int32(kid), threads=_threads(u.shape[1]))


def _bwd(kid, gain, da, u, b, g, lb):
    rows, n = u.shape
    out = (jax.ShapeDtypeStruct(u.shape, BF16), jax.ShapeDtypeStruct((rows if gain else 1, 2, n), F32))
    return jax.ffi.ffi_call("xs_ln_bwd", out)(da, u, b, g, lb, kid=np.int32(kid), threads=_threads(n))


@functools.lru_cache(maxsize=None)
def _op(kid: int, gain: bool, has_tap: bool):
    def back(res, da):
        u, b, g, lb = res
        dh, scr = _bwd(kid, gain, da, u, b, g, lb)
        dg, dlb = (scr[:, 0].sum(0), scr[:, 1].sum(0)) if gain else (jnp.zeros_like(g), jnp.zeros_like(lb))
        return dh, dh.astype(F32).sum(0), dg, dlb

    if has_tap:
        f = jax.custom_vjp(lambda u, tap, b, g, lb: _fwd(kid, u, b, g, lb))

        def back_tap(res, da):
            dh, db, dg, dlb = back(res, da)
            return dh, dh.astype(da.dtype), db, dg, dlb

        f.defvjp(lambda u, tap, b, g, lb: (_fwd(kid, u, b, g, lb), (u, b, g, lb)), back_tap)
    else:
        f = jax.custom_vjp(lambda u, b, g, lb: _fwd(kid, u, b, g, lb))
        f.defvjp(lambda u, b, g, lb: (_fwd(kid, u, b, g, lb), (u, b, g, lb)), back)
    return f


def rms_act(kind, eps, u, tap, b, g, gain: bool):
    """bf16(act(RMSNorm(f32(u) + b) * g)) for the output u (B, N) of a matrix product, with the kernels' backward pass.
    `tap` (zeros of u's shape and type, or None) receives the cotangent of u as well (see fast.dense). gain False: the gain is a
    constant and gets no gradient."""
    f = _op(_number(kind, eps, gain, int(u.shape[1])), bool(gain), tap is not None)
    b, g = b.astype(F32), g.astype(F32)
    lb = jax.lax.stop_gradient(g)
    return f(u, tap, b, g, lb) if tap is not None else f(u, b, g, lb)
