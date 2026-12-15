/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#ifndef LIBRARY_SRC_HIPMODULE_INIT_HPP_
#define LIBRARY_SRC_HIPMODULE_INIT_HPP_

#include "constmem.hpp"
#include "rocshmem/rocshmem_common.hpp"

namespace rocshmem {

// Host-side registry: populated by device-lib init functions so that
// rocshmem_hipmodule_init (host lib) can seed a JIT module's device globals
// without calling hipGetSymbolAddress (which requires a device image).
void rocshmem_register_ctx_default(rocshmem_ctx_t ctx);
void rocshmem_register_team_world(rocshmem_team_t team);
void rocshmem_register_team_shared(rocshmem_team_t team);
void rocshmem_register_constmem(const constmem_t &cm);

// Weak symbol: host lib provides a no-op; device lib overrides with the
// real hipMemcpyToSymbol(HIP_SYMBOL(constmem), ...) implementation.
// constmem.cpp calls this instead of using HIP_SYMBOL(constmem) directly,
// keeping the data-symbol reference out of librocshmem_host.so.
void flush_constmem_to_device(const constmem_t &cm);

}  // namespace rocshmem

#endif  // LIBRARY_SRC_HIPMODULE_INIT_HPP_
