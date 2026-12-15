/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/

#include "default_allocator.hpp"

namespace rocshmem {

// Definition lives in the host lib so both librocshmem_host.so and any
// executable that links librocshmem_device.a can resolve the symbol at
// dynamic-link time via the shared library.
HIPAllocator *default_allocator_{nullptr};

}  // namespace rocshmem
