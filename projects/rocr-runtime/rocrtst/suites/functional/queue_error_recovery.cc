/*
 * =============================================================================
 *   ROC Runtime Conformance Release License
 * =============================================================================
 * The University of Illinois/NCSA
 * Open Source License (NCSA)
 *
 * Copyright (c) 2024, Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Developed by:
 *
 *                 AMD Research and AMD ROC Software Development
 *
 *                 Advanced Micro Devices, Inc.
 *
 *                 www.amd.com
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 *  - Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimers.
 *  - Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimers in
 *    the documentation and/or other materials provided with the distribution.
 *  - Neither the names of <Name of Development Group, Name of Institution>,
 *    nor the names of its contributors may be used to endorse or promote
 *    products derived from this Software without specific prior written
 *    permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 *
 */

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

#include "suites/functional/queue_error_recovery.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"

static const int kRecoveryCycles = 3;
static const int kCallbackTimeoutMs = 5000;
static const int kDispatchTimeoutSec = 30;

struct RecoveryTestData {
  std::atomic<bool> cb_triggered{false};
  std::atomic<hsa_status_t> received_status{HSA_STATUS_SUCCESS};
  std::atomic<bool> queue_mismatch{false};
  hsa_queue_t** queue_pointer{nullptr};
};

static void RecoveryErrorCallback(hsa_status_t status, hsa_queue_t* source,
                                  void* data) {
  RecoveryTestData* td = reinterpret_cast<RecoveryTestData*>(data);
  if (!td) return;

  td->received_status.store(status, std::memory_order_release);
  td->cb_triggered.store(true, std::memory_order_release);

  if (td->queue_pointer && *td->queue_pointer) {
    if (!source || source->id != (*td->queue_pointer)->id)
      td->queue_mismatch.store(true, std::memory_order_release);
  }
}

static bool WaitForCallback(RecoveryTestData& td, int timeout_ms) {
  auto start = std::chrono::steady_clock::now();
  while (!td.cb_triggered.load(std::memory_order_acquire)) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();
    if (elapsed > timeout_ms) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

static uint64_t GetTimeoutTimestamp(uint32_t timeout_seconds) {
  uint64_t freq;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  uint64_t now;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now);
  return now + freq * timeout_seconds;
}

QueueErrorRecoveryTest::QueueErrorRecoveryTest() : TestBase() {
  set_num_iteration(10);
  set_title("RocR Queue Error Recovery Tests");
  set_description("Tests that after a queue error callback fires, the faulted "
                  "queue can be destroyed and a new queue can be created and "
                  "used for successful dispatches.");
}

QueueErrorRecoveryTest::~QueueErrorRecoveryTest() {}

void QueueErrorRecoveryTest::SetUp() {
  hsa_status_t err;
  TestBase::SetUp();
  if (test_skipped_) return;

  err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
}

void QueueErrorRecoveryTest::Run() {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::Run();
}

void QueueErrorRecoveryTest::DisplayTestInfo() {
  TestBase::DisplayTestInfo();
}

void QueueErrorRecoveryTest::DisplayResults() const {}

void QueueErrorRecoveryTest::Close() {
  TestBase::Close();
}

void QueueErrorRecoveryTest::RunOnAllGPUs(RecoveryErrorType error_type,
                                          hsa_status_t expected_status) {
  hsa_status_t err;

  std::vector<hsa_agent_t> cpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  std::vector<hsa_agent_t> gpus;
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (unsigned int i = 0; i < gpus.size(); ++i) {
    uint32_t features = 0;
    err = hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_FEATURE, &features);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpus[i], HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    RunRecoveryCycles(cpus[0], gpus[i], error_type, expected_status,
                      kRecoveryCycles);
  }
}

void QueueErrorRecoveryTest::RunRecoveryCycles(hsa_agent_t cpu,
                                               hsa_agent_t gpu,
                                               RecoveryErrorType error_type,
                                               hsa_status_t expected_status,
                                               int num_cycles) {
  hsa_status_t err;

  uint32_t queue_max = 0;
  err = hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  if (queue_max > 1024) queue_max = 1024;

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpu,
      rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  set_kernel_file_name("dispatch_time_kernels.hsaco");
  set_kernel_name("empty_kernel");
  err = rocrtst::LoadKernelFromObjFile(this, &gpu);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  uint64_t good_kernel_object = kernel_object();

  uint64_t trap_kernel_object = 0;
  if (error_type == RECOVERY_TRAP_ABORT) {
    set_kernel_file_name("trap_handler_test_kernels.hsaco");
    set_kernel_name("trap_abort");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    trap_kernel_object = kernel_object();
  }

  for (int cycle = 0; cycle < num_cycles; ++cycle) {
    if (verbosity() > 0) {
      std::cout << "    Cycle " << (cycle + 1) << "/" << num_cycles
                << ": trigger error..." << std::flush;
    }

    // --- Phase 1: Trigger error on a queue ---
    hsa_queue_t* err_queue = nullptr;
    RecoveryTestData err_data;
    err_data.queue_pointer = &err_queue;

    err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &err_data, 0, 0, &err_queue);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    hsa_signal_t err_signal;
    err = hsa_signal_create(1, 0, NULL, &err_signal);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    void* trap_out_buf = nullptr;

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.workgroup_size_x = 1;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = 1;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.completion_signal = err_signal;

    switch (error_type) {
      case RECOVERY_INVALID_DIMENSION:
        aql.setup = 4;
        aql.kernel_object = good_kernel_object;
        break;
      case RECOVERY_INVALID_GROUP_MEMORY:
        aql.setup = 1;
        aql.kernel_object = good_kernel_object;
        aql.group_segment_size = (uint32_t)-1;
        break;
      case RECOVERY_INVALID_KERNEL_OBJECT:
        aql.setup = 1;
        aql.kernel_object = 0;
        break;
      case RECOVERY_INVALID_PACKET_FORMAT:
        aql.setup = 1;
        aql.kernel_object = good_kernel_object;
        break;
      case RECOVERY_TRAP_ABORT:
        aql.setup = 1;
        aql.kernel_object = trap_kernel_object;
        {
          hsa_amd_memory_pool_t global_pool;
          global_pool.handle = (uint64_t)-1;
          err = hsa_amd_agent_iterate_memory_pools(gpu,
              rocrtst::GetGlobalMemoryPool, &global_pool);
          ASSERT_EQ(err, HSA_STATUS_SUCCESS);

          err = hsa_amd_memory_pool_allocate(global_pool,
              sizeof(int) * 64, 0, &trap_out_buf);
          ASSERT_EQ(err, HSA_STATUS_SUCCESS);

          void* trap_args = nullptr;
          err = hsa_amd_memory_pool_allocate(kernarg_pool, 8, 0, &trap_args);
          ASSERT_EQ(err, HSA_STATUS_SUCCESS);
          err = hsa_amd_agents_allow_access(1, &gpu, NULL, trap_args);
          ASSERT_EQ(err, HSA_STATUS_SUCCESS);
          memcpy(trap_args, &trap_out_buf, sizeof(void*));
          aql.kernarg_address = trap_args;
        }
        break;
    }

    const uint32_t queue_mask = err_queue->size - 1;
    uint64_t index = hsa_queue_load_write_index_relaxed(err_queue);
    hsa_queue_store_write_index_relaxed(err_queue, index + 1);

    rocrtst::WriteAQLToQueueLoc(err_queue, index, &aql);

    uint32_t aql_header;
    if (error_type == RECOVERY_INVALID_PACKET_FORMAT) {
      aql_header = 0xFFFF;
    } else {
      aql_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      aql_header |= HSA_FENCE_SCOPE_SYSTEM
                     << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
      aql_header |= HSA_FENCE_SCOPE_SYSTEM
                     << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    }

    rocrtst::AtomicSetPacketHeader(aql_header, aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            err_queue->base_address))[index & queue_mask]);

    hsa_signal_store_relaxed(err_queue->doorbell_signal, index);

    bool cb_fired = WaitForCallback(err_data, kCallbackTimeoutMs);
    ASSERT_TRUE(cb_fired) << "Error callback did not fire within "
        << kCallbackTimeoutMs << "ms";
    EXPECT_EQ(err_data.received_status.load(), expected_status)
        << "Callback reported unexpected error status";
    EXPECT_FALSE(err_data.queue_mismatch.load())
        << "Callback received wrong queue pointer";

    // --- Phase 2: Destroy faulted queue ---
    err = hsa_queue_destroy(err_queue);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to destroy faulted queue";

    hsa_signal_destroy(err_signal);

    if (error_type == RECOVERY_TRAP_ABORT) {
      if (aql.kernarg_address)
        hsa_memory_free(const_cast<void*>(aql.kernarg_address));
      if (trap_out_buf)
        hsa_memory_free(trap_out_buf);
      trap_out_buf = nullptr;
    }

    if (verbosity() > 0) {
      std::cout << " recovered..." << std::flush;
    }

    // --- Phase 3: Create new queue and dispatch good kernel ---
    hsa_queue_t* good_queue = nullptr;
    RecoveryTestData good_data;
    good_data.queue_pointer = &good_queue;

    err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &good_data, 0, 0,
                           &good_queue);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to create new queue after "
        "destroying faulted queue — possible KFD resource leak";

    hsa_signal_t good_signal;
    err = hsa_signal_create(1, 0, NULL, &good_signal);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    hsa_kernel_dispatch_packet_t good_aql;
    memset(&good_aql, 0, sizeof(good_aql));
    good_aql.setup = 1;
    good_aql.workgroup_size_x = 1;
    good_aql.workgroup_size_y = 1;
    good_aql.workgroup_size_z = 1;
    good_aql.grid_size_x = 1;
    good_aql.grid_size_y = 1;
    good_aql.grid_size_z = 1;
    good_aql.kernel_object = good_kernel_object;
    good_aql.completion_signal = good_signal;

    const uint32_t good_mask = good_queue->size - 1;
    uint64_t good_index = hsa_queue_load_write_index_relaxed(good_queue);
    hsa_queue_store_write_index_relaxed(good_queue, good_index + 1);

    rocrtst::WriteAQLToQueueLoc(good_queue, good_index, &good_aql);

    uint32_t good_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    good_header |= HSA_FENCE_SCOPE_SYSTEM
                   << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    good_header |= HSA_FENCE_SCOPE_SYSTEM
                   << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

    rocrtst::AtomicSetPacketHeader(good_header, good_aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            good_queue->base_address))[good_index & good_mask]);

    hsa_signal_store_relaxed(good_queue->doorbell_signal, good_index);

    uint64_t timeout = GetTimeoutTimestamp(kDispatchTimeoutSec);
    hsa_signal_value_t completion = hsa_signal_wait_scacquire(
        good_signal, HSA_SIGNAL_CONDITION_LT, 1, timeout,
        HSA_WAIT_STATE_ACTIVE);
    ASSERT_EQ(completion, 0)
        << "Good dispatch failed after queue recovery — agent state "
           "may be corrupted by previous error";

    EXPECT_FALSE(good_data.cb_triggered.load())
        << "Error callback fired on the recovery queue during a valid dispatch";

    hsa_queue_destroy(good_queue);
    hsa_signal_destroy(good_signal);

    if (verbosity() > 0) {
      std::cout << " verified OK" << std::endl;
    }
  }

  clear_code_object();
}

void QueueErrorRecoveryTest::TestRecoveryInvalidDimension() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Invalid Dimension ---" << std::endl;
  RunOnAllGPUs(RECOVERY_INVALID_DIMENSION,
               HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
}

void QueueErrorRecoveryTest::TestRecoveryInvalidGroupMemory() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Invalid Group Memory ---" << std::endl;
  RunOnAllGPUs(RECOVERY_INVALID_GROUP_MEMORY,
               HSA_STATUS_ERROR_INVALID_ALLOCATION);
}

void QueueErrorRecoveryTest::TestRecoveryInvalidKernelObject() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Invalid Kernel Object ---" << std::endl;
  RunOnAllGPUs(RECOVERY_INVALID_KERNEL_OBJECT,
               HSA_STATUS_ERROR_INVALID_CODE_OBJECT);
}

void QueueErrorRecoveryTest::TestRecoveryInvalidPacketFormat() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Invalid Packet Format ---" << std::endl;
  RunOnAllGPUs(RECOVERY_INVALID_PACKET_FORMAT,
               HSA_STATUS_ERROR_INVALID_PACKET_FORMAT);
}

void QueueErrorRecoveryTest::TestRecoveryTrapAbort() {
  if (verbosity() > 0)
    std::cout << "  --- Recovery: Trap Abort (s_trap 2) ---" << std::endl;
  RunOnAllGPUs(RECOVERY_TRAP_ABORT, HSA_STATUS_ERROR_EXCEPTION);
}

bool QueueErrorRecoveryTest::DispatchGoodKernel(hsa_agent_t gpu,
                                                hsa_queue_t* queue,
                                                hsa_amd_memory_pool_t kernarg_pool,
                                                uint64_t kernel_obj) {
  hsa_signal_t signal;
  if (hsa_signal_create(1, 0, NULL, &signal) != HSA_STATUS_SUCCESS)
    return false;

  hsa_kernel_dispatch_packet_t aql;
  memset(&aql, 0, sizeof(aql));
  aql.setup = 1;
  aql.workgroup_size_x = 1;
  aql.workgroup_size_y = 1;
  aql.workgroup_size_z = 1;
  aql.grid_size_x = 1;
  aql.grid_size_y = 1;
  aql.grid_size_z = 1;
  aql.kernel_object = kernel_obj;
  aql.completion_signal = signal;

  const uint32_t mask = queue->size - 1;
  uint64_t index = hsa_queue_load_write_index_relaxed(queue);
  hsa_queue_store_write_index_relaxed(queue, index + 1);
  rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

  uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
  rocrtst::AtomicSetPacketHeader(header, aql.setup,
      &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
          queue->base_address))[index & mask]);
  hsa_signal_store_relaxed(queue->doorbell_signal, index);

  uint64_t timeout = GetTimeoutTimestamp(kDispatchTimeoutSec);
  hsa_signal_value_t result = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_LT, 1, timeout, HSA_WAIT_STATE_ACTIVE);
  hsa_signal_destroy(signal);
  return (result == 0);
}

static const int kMultiQueueCount = 16;

void QueueErrorRecoveryTest::TestMultiQueueParallelErrors() {
  if (verbosity() > 0)
    std::cout << "  --- Multi-Queue Parallel Errors (" << kMultiQueueCount
              << " queues) ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    uint32_t queue_max = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    hsa_amd_memory_pool_t kernarg_pool;
    err = hsa_amd_agent_iterate_memory_pools(cpus[0],
        rocrtst::GetKernArgMemoryPool, &kernarg_pool);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t good_kernel = kernel_object();

    hsa_queue_t* queues[kMultiQueueCount];
    RecoveryTestData data[kMultiQueueCount];
    hsa_signal_t signals[kMultiQueueCount];

    // Phase 1: Create all queues and trigger errors simultaneously
    for (int i = 0; i < kMultiQueueCount; ++i) {
      data[i].queue_pointer = &queues[i];
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &data[i], 0, 0, &queues[i]);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);
      err = hsa_signal_create(1, 0, NULL, &signals[i]);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    }

    // Submit invalid dimension to all queues
    for (int i = 0; i < kMultiQueueCount; ++i) {
      hsa_kernel_dispatch_packet_t aql;
      memset(&aql, 0, sizeof(aql));
      aql.setup = 4;
      aql.workgroup_size_x = 1;
      aql.workgroup_size_y = 1;
      aql.workgroup_size_z = 1;
      aql.grid_size_x = 1;
      aql.grid_size_y = 1;
      aql.grid_size_z = 1;
      aql.kernel_object = good_kernel;
      aql.completion_signal = signals[i];

      const uint32_t mask = queues[i]->size - 1;
      uint64_t index = hsa_queue_load_write_index_relaxed(queues[i]);
      hsa_queue_store_write_index_relaxed(queues[i], index + 1);
      rocrtst::WriteAQLToQueueLoc(queues[i], index, &aql);

      uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
      header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
      rocrtst::AtomicSetPacketHeader(header, aql.setup,
          &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
              queues[i]->base_address))[index & mask]);
      hsa_signal_store_relaxed(queues[i]->doorbell_signal, index);
    }

    // Phase 2: Wait for all callbacks
    for (int i = 0; i < kMultiQueueCount; ++i) {
      bool fired = WaitForCallback(data[i], kCallbackTimeoutMs);
      EXPECT_TRUE(fired) << "Queue " << i << " callback did not fire";
      EXPECT_EQ(data[i].received_status.load(),
                HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS)
          << "Queue " << i << " wrong error status";
    }

    // Phase 3: Destroy all faulted queues
    for (int i = 0; i < kMultiQueueCount; ++i) {
      err = hsa_queue_destroy(queues[i]);
      EXPECT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to destroy queue " << i;
      hsa_signal_destroy(signals[i]);
    }

    if (verbosity() > 0)
      std::cout << "    All " << kMultiQueueCount
                << " faulted queues destroyed" << std::endl;

    // Phase 4: Create new queues and verify good dispatch on each
    for (int i = 0; i < kMultiQueueCount; ++i) {
      hsa_queue_t* rq = nullptr;
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             NULL, NULL, 0, 0, &rq);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to create recovery queue "
          << i << " — possible KFD resource leak";

      bool ok = DispatchGoodKernel(gpu, rq, kernarg_pool, good_kernel);
      EXPECT_TRUE(ok) << "Good dispatch failed on recovery queue " << i;
      hsa_queue_destroy(rq);
    }

    if (verbosity() > 0)
      std::cout << "    All " << kMultiQueueCount
                << " recovery queues dispatched OK" << std::endl;

    clear_code_object();
  }
}

void QueueErrorRecoveryTest::TestInterleavedGoodBadDispatches() {
  if (verbosity() > 0)
    std::cout << "  --- Interleaved Good/Bad Dispatches ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    uint32_t queue_max = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    hsa_amd_memory_pool_t kernarg_pool;
    err = hsa_amd_agent_iterate_memory_pools(cpus[0],
        rocrtst::GetKernArgMemoryPool, &kernarg_pool);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t good_kernel = kernel_object();

    for (int cycle = 0; cycle < 3; ++cycle) {
      if (verbosity() > 0)
        std::cout << "    Cycle " << (cycle + 1) << "/3:" << std::flush;

      hsa_queue_t* queue = nullptr;
      RecoveryTestData td;
      td.queue_pointer = &queue;

      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &td, 0, 0, &queue);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);

      // Step 1: Good dispatch
      bool ok = DispatchGoodKernel(gpu, queue, kernarg_pool, good_kernel);
      ASSERT_TRUE(ok) << "Initial good dispatch failed";
      EXPECT_FALSE(td.cb_triggered.load()) << "Spurious callback on good dispatch";
      if (verbosity() > 0) std::cout << " good1" << std::flush;

      // Step 2: Bad dispatch (invalid dimension)
      td.cb_triggered.store(false);
      td.received_status.store(HSA_STATUS_SUCCESS);
      {
        hsa_signal_t bad_sig;
        hsa_signal_create(1, 0, NULL, &bad_sig);

        hsa_kernel_dispatch_packet_t aql;
        memset(&aql, 0, sizeof(aql));
        aql.setup = 4;
        aql.workgroup_size_x = 1;
        aql.workgroup_size_y = 1;
        aql.workgroup_size_z = 1;
        aql.grid_size_x = 1;
        aql.grid_size_y = 1;
        aql.grid_size_z = 1;
        aql.kernel_object = good_kernel;
        aql.completion_signal = bad_sig;

        const uint32_t mask = queue->size - 1;
        uint64_t index = hsa_queue_load_write_index_relaxed(queue);
        hsa_queue_store_write_index_relaxed(queue, index + 1);
        rocrtst::WriteAQLToQueueLoc(queue, index, &aql);

        uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
        header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
        rocrtst::AtomicSetPacketHeader(header, aql.setup,
            &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
                queue->base_address))[index & mask]);
        hsa_signal_store_relaxed(queue->doorbell_signal, index);

        bool fired = WaitForCallback(td, kCallbackTimeoutMs);
        ASSERT_TRUE(fired) << "Error callback did not fire on bad dispatch";
        EXPECT_EQ(td.received_status.load(),
                  HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS);
        hsa_signal_destroy(bad_sig);
      }
      if (verbosity() > 0) std::cout << " bad" << std::flush;

      // Step 3: Destroy and recreate
      hsa_queue_destroy(queue);
      queue = nullptr;

      RecoveryTestData td2;
      hsa_queue_t* queue2 = nullptr;
      td2.queue_pointer = &queue2;
      err = hsa_queue_create(gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                             RecoveryErrorCallback, &td2, 0, 0, &queue2);
      ASSERT_EQ(err, HSA_STATUS_SUCCESS);

      // Step 4: Good dispatch on new queue
      ok = DispatchGoodKernel(gpu, queue2, kernarg_pool, good_kernel);
      ASSERT_TRUE(ok) << "Good dispatch after recovery failed";
      EXPECT_FALSE(td2.cb_triggered.load()) << "Spurious callback on recovery";
      hsa_queue_destroy(queue2);
      if (verbosity() > 0) std::cout << " good2 OK" << std::endl;
    }

    clear_code_object();
  }
}

void QueueErrorRecoveryTest::TestCrossAgentRecovery() {
  if (verbosity() > 0)
    std::cout << "  --- Cross-Agent Recovery ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  // Filter to dispatch-capable GPUs
  std::vector<hsa_agent_t> dispatch_gpus;
  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)
      dispatch_gpus.push_back(gpu);
  }

  if (dispatch_gpus.size() < 2) {
    std::cout << "  SKIPPED: requires 2+ GPUs (found "
              << dispatch_gpus.size() << ")" << std::endl;
    return;
  }

  hsa_amd_memory_pool_t kernarg_pool;
  err = hsa_amd_agent_iterate_memory_pools(cpus[0],
      rocrtst::GetKernArgMemoryPool, &kernarg_pool);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  for (unsigned int i = 0; i < dispatch_gpus.size(); ++i) {
    hsa_agent_t err_gpu = dispatch_gpus[i];
    hsa_agent_t good_gpu = dispatch_gpus[(i + 1) % dispatch_gpus.size()];

    char err_name[64] = {0}, good_name[64] = {0};
    hsa_agent_get_info(err_gpu, HSA_AGENT_INFO_NAME, err_name);
    hsa_agent_get_info(good_gpu, HSA_AGENT_INFO_NAME, good_name);
    if (verbosity() > 0)
      std::cout << "    Error on " << err_name << ", recover on "
                << good_name << "..." << std::flush;

    uint32_t queue_max = 0;
    hsa_agent_get_info(err_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_max);
    if (queue_max > 1024) queue_max = 1024;

    // Load kernel for error GPU
    set_kernel_file_name("dispatch_time_kernels.hsaco");
    set_kernel_name("empty_kernel");
    err = rocrtst::LoadKernelFromObjFile(this, &err_gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t err_kernel = kernel_object();

    // Trigger error on err_gpu
    hsa_queue_t* eq = nullptr;
    RecoveryTestData ed;
    ed.queue_pointer = &eq;
    err = hsa_queue_create(err_gpu, queue_max, HSA_QUEUE_TYPE_SINGLE,
                           RecoveryErrorCallback, &ed, 0, 0, &eq);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);

    hsa_signal_t esig;
    hsa_signal_create(1, 0, NULL, &esig);

    hsa_kernel_dispatch_packet_t aql;
    memset(&aql, 0, sizeof(aql));
    aql.setup = 4;
    aql.workgroup_size_x = 1;
    aql.workgroup_size_y = 1;
    aql.workgroup_size_z = 1;
    aql.grid_size_x = 1;
    aql.grid_size_y = 1;
    aql.grid_size_z = 1;
    aql.kernel_object = err_kernel;
    aql.completion_signal = esig;

    const uint32_t mask = eq->size - 1;
    uint64_t index = hsa_queue_load_write_index_relaxed(eq);
    hsa_queue_store_write_index_relaxed(eq, index + 1);
    rocrtst::WriteAQLToQueueLoc(eq, index, &aql);

    uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    rocrtst::AtomicSetPacketHeader(header, aql.setup,
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            eq->base_address))[index & mask]);
    hsa_signal_store_relaxed(eq->doorbell_signal, index);

    bool fired = WaitForCallback(ed, kCallbackTimeoutMs);
    ASSERT_TRUE(fired) << "Error callback did not fire on " << err_name;

    hsa_queue_destroy(eq);
    hsa_signal_destroy(esig);

    // Now dispatch on good_gpu
    uint32_t gq_max = 0;
    hsa_agent_get_info(good_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &gq_max);
    if (gq_max > 1024) gq_max = 1024;

    err = rocrtst::LoadKernelFromObjFile(this, &good_gpu);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS);
    uint64_t good_kernel = kernel_object();

    hsa_queue_t* gq = nullptr;
    err = hsa_queue_create(good_gpu, gq_max, HSA_QUEUE_TYPE_SINGLE,
                           NULL, NULL, 0, 0, &gq);
    ASSERT_EQ(err, HSA_STATUS_SUCCESS) << "Failed to create queue on "
        << good_name << " after error on " << err_name;

    bool ok = DispatchGoodKernel(good_gpu, gq, kernarg_pool, good_kernel);
    ASSERT_TRUE(ok) << "Good dispatch on " << good_name
        << " failed after error on " << err_name
        << " — cross-agent state corruption";
    hsa_queue_destroy(gq);

    if (verbosity() > 0)
      std::cout << " OK" << std::endl;
    clear_code_object();
  }
}

static const int kExtendedCycles = 20;

void QueueErrorRecoveryTest::TestExtendedRecoveryCycles() {
  if (verbosity() > 0)
    std::cout << "  --- Extended Recovery Cycles (" << kExtendedCycles
              << " cycles, all error types) ---" << std::endl;

  hsa_status_t err;
  std::vector<hsa_agent_t> cpus, gpus;
  err = hsa_iterate_agents(rocrtst::IterateCPUAgents, &cpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);
  err = hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus);
  ASSERT_EQ(err, HSA_STATUS_SUCCESS);

  struct ErrorSpec {
    RecoveryErrorType type;
    hsa_status_t status;
    const char* name;
  };
  ErrorSpec errors[] = {
    {RECOVERY_INVALID_DIMENSION, HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS,
     "InvalidDimension"},
    {RECOVERY_INVALID_GROUP_MEMORY, HSA_STATUS_ERROR_INVALID_ALLOCATION,
     "InvalidGroupMemory"},
    {RECOVERY_INVALID_KERNEL_OBJECT, HSA_STATUS_ERROR_INVALID_CODE_OBJECT,
     "InvalidKernelObject"},
    {RECOVERY_INVALID_PACKET_FORMAT, HSA_STATUS_ERROR_INVALID_PACKET_FORMAT,
     "InvalidPacketFormat"},
  };

  for (auto& gpu : gpus) {
    uint32_t features = 0;
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_FEATURE, &features);
    if (!(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) continue;

    char name[64] = {0};
    hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
    if (verbosity() > 0)
      std::cout << "  GPU: " << name << std::endl;

    for (auto& e : errors) {
      if (verbosity() > 0)
        std::cout << "    " << e.name << ": " << std::flush;
      RunRecoveryCycles(cpus[0], gpu, e.type, e.status, kExtendedCycles);
      if (verbosity() > 0)
        std::cout << "    " << kExtendedCycles << " cycles OK" << std::endl;
    }
  }
}
