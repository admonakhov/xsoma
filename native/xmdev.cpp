// Changes what XLA reads as the attributes of the GPU (train.py: XSOMA_XLA_DESC). train.py preloads this library and gives the new values
// as XSOMA_CUATTR_<number of the attribute>=<value>. XLA then builds the kernels for a GPU with these attributes. No file of jaxlib changes.
// JAX does not know about it, so each choice needs its own folder of stored programs.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern "C" {
typedef int (*attr_fn)(int*, int, int);
typedef void* (*dlsym_fn)(void*, const char*);
static attr_fn real_attr = nullptr;
static dlsym_fn real_dlsym = nullptr;
static void find_dlsym() {
  if (real_dlsym) return;
  const char* vers[] = {"GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17"};
  for (int i = 0; i < 3 && !real_dlsym; i++) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", vers[i]);
}
int changed_cuDeviceGetAttribute(int* pi, int attrib, int dev) {
  if (!real_attr) return 999;
  int rc = real_attr(pi, attrib, dev);
  char name[64];
  snprintf(name, sizeof name, "XSOMA_CUATTR_%d", attrib);
  const char* v = getenv(name);
  if (v && rc == 0) *pi = atoi(v);
  return rc;
}
void* dlsym(void* handle, const char* name) {
  find_dlsym();
  if (!real_dlsym) return nullptr;
  void* p = real_dlsym(handle, name);
  if (p && name && strcmp(name, "cuDeviceGetAttribute") == 0 && getenv("XSOMA_CUATTR_ON")) {
    real_attr = (attr_fn)p;
    return (void*)&changed_cuDeviceGetAttribute;
  }
  return p;
}
}
