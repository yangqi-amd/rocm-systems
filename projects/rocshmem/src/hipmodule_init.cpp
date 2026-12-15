/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

/**
 * @file hipmodule_init.cpp
 * @brief Host-side registry for device-global values and rocshmem_hipmodule_init.
 *
 * During normal init, the device library writes ROCSHMEM_CTX_DEFAULT,
 * ROCSHMEM_TEAM_WORLD, ROCSHMEM_TEAM_SHARED, and constmem to the main
 * executable's device image via hipMemcpyToSymbol.  It also registers copies
 * of those values here (host-side) via the rocshmem_register_* functions.
 *
 * rocshmem_hipmodule_init then uses hipModuleGetGlobal + hipMemcpy(HostToDevice)
 * to seed a JIT-loaded HIP module with the same values, without needing
 * hipGetSymbolAddress (which requires device symbols in the main executable).
 * This allows rocshmem_hipmodule_init to live in librocshmem.so (host lib)
 * rather than the device-only static library.
 */

#include <hip/hip_runtime.h>

#include "constmem.hpp"
#include "hipmodule_init.hpp"
#include "log.hpp"
#include "rocshmem/rocshmem.hpp"

namespace rocshmem {

namespace {

struct Registry {
  rocshmem_ctx_t  ctx_default   {};
  rocshmem_team_t team_world    {nullptr};
  rocshmem_team_t team_shared   {nullptr};
  constmem_t      cm            {};
  bool            cm_valid      {false};
} g_registry;

// Copy a value from the host registry to a named device global in a module.
// Returns ROCSHMEM_SUCCESS / ROCSHMEM_ERROR.
template <typename T>
static int copy_registry_to_module(const T &host_value,
    const char *symbol_name, size_t expected_size,
    hipModule_t module, hipStream_t stream, const char *label) {

  void *target {nullptr};
  size_t sym_size {0};
  hipError_t err = hipModuleGetGlobal(&target, &sym_size, module, symbol_name);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to get %s symbol from module: %s",
              label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  if (sym_size != expected_size) {
    LOG_ERROR("Symbol size mismatch for %s. Expected %zu, got %zu",
              label, expected_size, sym_size);
    return ROCSHMEM_ERROR;
  }

  err = hipMemcpyAsync(target, &host_value, expected_size,
                       hipMemcpyHostToDevice, stream);
  if (err != hipSuccess) {
    LOG_ERROR("Failed to copy %s to device module: %s",
              label, hipGetErrorString(err));
    return ROCSHMEM_ERROR;
  }
  return ROCSHMEM_SUCCESS;
}

}  // namespace

void rocshmem_register_ctx_default(rocshmem_ctx_t ctx) {
  g_registry.ctx_default = ctx;
}

void rocshmem_register_team_world(rocshmem_team_t team) {
  g_registry.team_world = team;
}

void rocshmem_register_team_shared(rocshmem_team_t team) {
  g_registry.team_shared = team;
}

void rocshmem_register_constmem(const constmem_t &cm) {
  g_registry.cm       = cm;
  g_registry.cm_valid = true;
}

// Default (weak) no-op: active only when librocshmem_device.a is not linked
// (host-only executable). The device lib overrides this with a strong symbol
// that does hipMemcpyToSymbol(HIP_SYMBOL(constmem), ...).
__attribute__((weak)) void flush_constmem_to_device(const constmem_t &) {}

// Deprecated — use rocshmem_hipmodule_init() instead.
__host__ void *rocshmem_get_device_ctx() {
  return g_registry.ctx_default.ctx_opaque;
}

__host__ int rocshmem_hipmodule_init(hipModule_t module, hipStream_t stream) {
  if (stream == nullptr) {
    stream = hipStreamPerThread;
  }

  if (copy_registry_to_module(g_registry.ctx_default,
                              "ROCSHMEM_CTX_DEFAULT",
                              sizeof(rocshmem_ctx_t),
                              module, stream,
                              "ROCSHMEM_CTX_DEFAULT") != ROCSHMEM_SUCCESS) {
    return ROCSHMEM_ERROR;
  }
  if (copy_registry_to_module(g_registry.team_world,
                              "ROCSHMEM_TEAM_WORLD",
                              sizeof(rocshmem_team_t),
                              module, stream,
                              "ROCSHMEM_TEAM_WORLD") != ROCSHMEM_SUCCESS) {
    return ROCSHMEM_ERROR;
  }
  if (copy_registry_to_module(g_registry.team_shared,
                              "ROCSHMEM_TEAM_SHARED",
                              sizeof(rocshmem_team_t),
                              module, stream,
                              "ROCSHMEM_TEAM_SHARED") != ROCSHMEM_SUCCESS) {
    return ROCSHMEM_ERROR;
  }
  if (g_registry.cm_valid) {
    void *probe{nullptr}; size_t probe_size{0};
    if (hipModuleGetGlobal(&probe, &probe_size, module,
                           "_ZN8rocshmem8constmemE") == hipSuccess) {
      copy_registry_to_module(g_registry.cm,
                              "_ZN8rocshmem8constmemE",
                              sizeof(constmem_t),
                              module, stream, "constmem");
    } else {
      LOG_WARN("constmem not in module — module does not use rocshmem "
               "device APIs that read constmem directly");
    }
  }
  return ROCSHMEM_SUCCESS;
}

}  // namespace rocshmem
