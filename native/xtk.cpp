// Our own CUDA kernels, called from the JAX programs through XLA's FFI.
// The CUDA C text comes from Python at run time (xsoma/tailgen.py and xsoma/lnk.py write it). NVRTC compiles it at the first call, so no
// nvcc is needed. The kernels are launched with the driver API on the stream that XLA hands to the handler, so XLA can record the
// launches into its CUDA graphs (the handlers are registered with the command-buffer trait, see xsoma/tailk.py).
//
// The tail of an imagined step (xsoma/tailgen.py), one thread block = 32 rows x `lanes` warps:
//   xs_tail_fwd     in : S, Y, A, AL, CX (one row per world), TAB, C             out: S1, FE, R, DN, EX
//   xs_tail_bwd     in : S, Y, S1, EX, A, AL, CX, TAB, C, GS1, GFE, GR, GDN       out: GS, GY, GA, GAL
//   xs_tail_wm_fwd  in : S, Y, TAB, C                                             out: S1, FE
//   xs_tail_wm_bwd  in : S, Y, S1, TAB, C, GS1, GFE                               out: GS, GY
// The normalized layers (xsoma/lnk.py), one thread block = one row:
//   xs_ln_fwd       in : U (B, N), BIAS, GAIN (N)                                 out: A (B, N)
//   xs_ln_bwd       in : DA, U (B, N), BIAS, GAIN (N)                             out: DH (B, N), SCR (B, 2, N)
#include <cuda.h>
#include <nvrtc.h>

#include <cstdio>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using In = ffi::AnyBuffer;
using Out = ffi::Result<ffi::AnyBuffer>;

struct Kernels {  // one text, its PTX, and per CUDA context the loaded module and its functions
  std::string src, ptx;
  std::map<CUcontext, CUmodule> modules;
  std::map<std::pair<CUcontext, std::string>, CUfunction> functions;
  void set(const char* text) { src = text; ptx.clear(); modules.clear(); functions.clear(); }
};
static std::mutex MU;
static Kernels TAIL, LAYER;
static std::string ERR;

extern "C" void xtk_set_tail_source(const char* text) { std::lock_guard<std::mutex> lock(MU); TAIL.set(text); }
extern "C" void xtk_set_layer_source(const char* text) { std::lock_guard<std::mutex> lock(MU); LAYER.set(text); }
extern "C" const char* xtk_last_error() { return ERR.c_str(); }

static bool compile(Kernels& k, int major, int minor) {
  char arch[64];
  snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", major, minor);
  const char* opts[] = {arch, "--use_fast_math"};
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, k.src.c_str(), "xtk_kernels.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) { ERR = "nvrtcCreateProgram failed"; return false; }
  if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
    size_t n = 0; nvrtcGetProgramLogSize(prog, &n); std::string log(n, 0); nvrtcGetProgramLog(prog, &log[0]);
    ERR = "NVRTC compile failed: " + log.substr(0, 4000); return false;
  }
  size_t n = 0; nvrtcGetPTXSize(prog, &n); k.ptx.assign(n, 0); nvrtcGetPTX(prog, &k.ptx[0]); nvrtcDestroyProgram(&prog);
  return true;
}

// The module of the current CUDA context, compiled and loaded at the first use. The caller holds the lock.
static bool module_of(Kernels& k, CUcontext ctx, CUmodule& m) {
  auto it = k.modules.find(ctx);
  if (it != k.modules.end()) { m = it->second; return true; }
  if (k.src.empty()) { ERR = "xtk: no kernel text"; return false; }
  if (k.ptx.empty()) {
    CUdevice dev; int major = 8, minor = 0;
    if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
    // NVRTC of CUDA 12 doesn't know every newer GPU. The code of Hopper runs there too.
    if (!compile(k, major, minor) && (major < 10 || !compile(k, 9, 0))) return false;
  }
  if (cuModuleLoadData(&m, k.ptx.c_str()) != CUDA_SUCCESS) { ERR = "xtk: cuModuleLoadData failed"; return false; }
  k.modules[ctx] = m;
  return true;
}

static CUfunction function_of(Kernels& k, const std::string& name) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) { ERR = "xtk: no current CUDA context"; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  auto key = std::make_pair(ctx, name);
  auto it = k.functions.find(key);
  if (it != k.functions.end()) return it->second;
  CUmodule m; CUfunction f = nullptr;
  if (!module_of(k, ctx, m)) return nullptr;
  if (cuModuleGetFunction(&f, m, name.c_str()) != CUDA_SUCCESS) { ERR = "xtk: no kernel " + name; return nullptr; }
  return k.functions[key] = f;
}

// ---------------------------------------------------------------- the tail
static bool is_f32(const ffi::AnyBuffer& b) { return b.element_type() == ffi::DataType::F32; }

// `rows`: every buffer that must hold one row per world. `args`: the kernel's arguments in order, without the last one, B.
static ffi::Error launch_tail(const char* name, CUstream stream, int lanes, std::initializer_list<ffi::AnyBuffer> rows, In tab, In c, std::vector<void*> args) {
  if (lanes < 1 || lanes > 32) return ffi::Error::InvalidArgument(std::string(name) + ": lanes must be 1 to 32");
  int B = rows.begin()->dimensions().size() == 2 ? (int)rows.begin()->dimensions()[0] : -1;
  for (const auto& b : rows)
    if (!is_f32(b) || b.dimensions().size() < 1 || b.dimensions()[0] != B) return ffi::Error::InvalidArgument(std::string(name) + ": operands must be float32 with one row per world");
  if (!is_f32(tab) || !is_f32(c)) return ffi::Error::InvalidArgument(std::string(name) + ": TAB and C must be float32");
  CUfunction f = function_of(TAIL, name);
  if (f == nullptr) return ffi::Error::Internal(ERR);
  std::vector<void*> p;
  for (auto& x : args) p.push_back(&x);
  p.push_back(&B);
  if (cuLaunchKernel(f, (B + 31) / 32, 1, 1, 32 * lanes, 1, 1, 0, stream, p.data(), nullptr) != CUDA_SUCCESS) return ffi::Error::Internal(std::string(name) + ": launch failed");
  return ffi::Error::Success();
}

#define D(x) x.untyped_data()
#define DR(x) x->untyped_data()

static ffi::Error TailFwd(CUstream stream, int32_t lanes, In S, In Y, In A, In AL, In CX, In TAB, In C, Out S1, Out FE, Out R, Out DN, Out EX) {
  return launch_tail("xs_tail_fwd", stream, lanes, {S, Y, A, AL, CX, *S1, *FE, *R, *DN, *EX}, TAB, C,
                     {D(S), D(Y), D(A), D(AL), D(CX), D(TAB), D(C), DR(S1), DR(FE), DR(R), DR(DN), DR(EX)});
}

static ffi::Error TailBwd(CUstream stream, int32_t lanes, In S, In Y, In S1, In EX, In A, In AL, In CX, In TAB, In C, In GS1, In GFE, In GR, In GDN, Out GS, Out GY, Out GA, Out GAL) {
  return launch_tail("xs_tail_bwd", stream, lanes, {S, Y, S1, EX, A, AL, CX, GS1, GFE, GR, GDN, *GS, *GY, *GA, *GAL}, TAB, C,
                     {D(S), D(Y), D(S1), D(EX), D(A), D(AL), D(CX), D(TAB), D(C), D(GS1), D(GFE), D(GR), D(GDN), DR(GS), DR(GY), DR(GA), DR(GAL)});
}

static ffi::Error TailWmFwd(CUstream stream, int32_t lanes, In S, In Y, In TAB, In C, Out S1, Out FE) {
  return launch_tail("xs_tail_wm_fwd", stream, lanes, {S, Y, *S1, *FE}, TAB, C, {D(S), D(Y), D(TAB), D(C), DR(S1), DR(FE)});
}

static ffi::Error TailWmBwd(CUstream stream, int32_t lanes, In S, In Y, In S1, In TAB, In C, In GS1, In GFE, Out GS, Out GY) {
  return launch_tail("xs_tail_wm_bwd", stream, lanes, {S, Y, S1, GS1, GFE, *GS, *GY}, TAB, C,
                     {D(S), D(Y), D(S1), D(TAB), D(C), D(GS1), D(GFE), DR(GS), DR(GY)});
}

#define ARG .Arg<In>()
#define RET .Ret<ffi::AnyBuffer>()
#define TAIL_BINDING ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("lanes")
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailFwd, TailFwd, TAIL_BINDING ARG ARG ARG ARG ARG ARG ARG RET RET RET RET RET);
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailBwd, TailBwd, TAIL_BINDING ARG ARG ARG ARG ARG ARG ARG ARG ARG ARG ARG ARG ARG RET RET RET RET);
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailWmFwd, TailWmFwd, TAIL_BINDING ARG ARG ARG ARG RET RET);
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailWmBwd, TailWmBwd, TAIL_BINDING ARG ARG ARG ARG ARG ARG ARG RET RET);

// ---------------------------------------------------------------- the normalized layers
static ffi::Error launch_layer(const char* stem, CUstream stream, int kid, int threads, std::initializer_list<ffi::AnyBuffer> rows, std::initializer_list<ffi::AnyBuffer> units,
                               std::vector<void*> args) {
  const auto dims = rows.begin()->dimensions();
  if (dims.size() != 2 || threads < 32 || threads > 1024 || threads % 32 != 0) return ffi::Error::InvalidArgument("xs_ln: the layer must be (B, N) and threads a multiple of 32");
  for (const auto& b : rows)
    if (b.element_type() != ffi::DataType::BF16 || b.dimensions().size() != 2 || b.dimensions()[0] != dims[0] || b.dimensions()[1] != dims[1])
      return ffi::Error::InvalidArgument("xs_ln: the rows must be bf16 (B, N)");
  for (const auto& b : units)
    if (!is_f32(b) || b.element_count() != (size_t)dims[1]) return ffi::Error::InvalidArgument("xs_ln: bias and gain must be float32 (N)");
  CUfunction f = function_of(LAYER, std::string(stem) + std::to_string(kid));
  if (f == nullptr) return ffi::Error::Internal(ERR);
  std::vector<void*> p;
  for (auto& x : args) p.push_back(&x);
  if (cuLaunchKernel(f, (int)dims[0], 1, 1, threads, 1, 1, 0, stream, p.data(), nullptr) != CUDA_SUCCESS) return ffi::Error::Internal("xs_ln: launch failed");
  return ffi::Error::Success();
}

static ffi::Error LnFwd(CUstream stream, int32_t kid, int32_t threads, In U, In BD, In G, In LB, Out A) {
  return launch_layer("rms_fwd_", stream, kid, threads, {U, *A}, {BD, G}, {D(U), D(BD), D(G), D(LB), DR(A)});
}

static ffi::Error LnBwd(CUstream stream, int32_t kid, int32_t threads, In DA, In U, In BD, In G, In LB, Out DH, Out SCR) {
  if (!is_f32(*SCR)) return ffi::Error::InvalidArgument("xs_ln_bwd: SCR must be float32");
  return launch_layer("rms_bwd_", stream, kid, threads, {DA, U, *DH}, {BD, G}, {D(DA), D(U), D(BD), D(G), D(LB), DR(DH), DR(SCR)});
}

#define LAYER_BINDING ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Attr<int32_t>("kid").Attr<int32_t>("threads")
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkLnFwd, LnFwd, LAYER_BINDING ARG ARG ARG ARG RET);
XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkLnBwd, LnBwd, LAYER_BINDING ARG ARG ARG ARG ARG RET RET);

// Compile and load the kernels on one GPU ahead of the first program that calls them.
extern "C" int xtk_prepare(int gpu) {
  CUdevice dev; CUcontext ctx; CUmodule m;
  if (cuDeviceGet(&dev, gpu) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS) return 1;
  std::lock_guard<std::mutex> lock(MU);
  return (TAIL.src.empty() || module_of(TAIL, ctx, m)) && (LAYER.src.empty() || module_of(LAYER, ctx, m)) ? 0 : 2;
}
