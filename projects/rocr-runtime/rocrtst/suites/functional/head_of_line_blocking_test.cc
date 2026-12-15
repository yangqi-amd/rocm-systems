/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/head_of_line_blocking_test.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/os.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_common.h"

namespace {

constexpr size_t kCopyBytes = 4 * 1024;

// The call that saturates the ring must return well inside this bound even
// when the ring stays full for the whole test; a caller that is still
// blocked after this long has not been bounded at all.
constexpr std::chrono::seconds kBoundedCallBudget(7);

// Held well under kBoundedCallBudget, and under the fix's own internal
// timeout, so a bounded call that still waits for the held dependency
// (rather than failing or succeeding independently of it) is caught.
constexpr std::chrono::seconds kHeldDependencyDuration(3);

// Threads enough to saturate a 64-slot ring with 2 packets (one barrier, one
// dispatch) each, with margin.
constexpr int kSaturatingThreads = 48;

class Signal {
 public:
  explicit Signal(hsa_signal_value_t initial) {
    created_ = hsa_signal_create(initial, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS;
  }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  // See batch_copy_dep_signal_limit_test.cc: skip the destructor's
  // hsa_signal_destroy when a copy that references this signal may still be
  // outstanding at test teardown.
  void Leak() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

class DeviceBuf {
 public:
  DeviceBuf() = default;
  ~DeviceBuf() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes,
                       const std::vector<hsa_agent_t>& agents) {
    hsa_status_t err = hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr_);
    if (err != HSA_STATUS_SUCCESS) {
      ptr_ = nullptr;
      return err;
    }
    return hsa_amd_agents_allow_access(static_cast<uint32_t>(agents.size()), agents.data(),
                                       nullptr, ptr_);
  }
  void* get() const { return ptr_; }
  void Leak() { ptr_ = nullptr; }

 private:
  void* ptr_ = nullptr;
};

}  // namespace

HeadOfLineBlockingTest::HeadOfLineBlockingTest() : TestBase() {
  set_title("RocR Head-of-Line Blocking On The Internal Kernel Blit Queue");
  set_description(
      "Checks that a submission on the internal kernel-blit queue returns in "
      "bounded time instead of spinning indefinitely behind another "
      "caller's still-pending dependency, whether the hazard is ring room "
      "(a saturated queue) or the blit's own lazy first-use initialization.");
}

HeadOfLineBlockingTest::~HeadOfLineBlockingTest() {}

void HeadOfLineBlockingTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void HeadOfLineBlockingTest::Run() { TestBase::Run(); }
void HeadOfLineBlockingTest::Close() { TestBase::Close(); }
void HeadOfLineBlockingTest::DisplayResults() const { TestBase::DisplayResults(); }
void HeadOfLineBlockingTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

namespace {
// Never used with an infinite timeout in this test: a wait that could itself
// hang would defeat the point of a test about bounded waits. Generous enough
// to drain every retired packet after the held dependency releases.
constexpr uint64_t kCleanupWaitSeconds = 20;

bool BoundedWaitForZero(hsa_signal_t signal, uint64_t timeout_s) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  return hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * timeout_s,
                                   HSA_WAIT_STATE_BLOCKED) == 0;
}
}  // namespace

void HeadOfLineBlockingTest::QueueFullBoundedWaitTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  DeviceBuf src, dst;
  ASSERT_SUCCESS(src.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dst.Allocate(device_pool(), kCopyBytes, agents));

  // One held-open dependency gates every saturating copy, so none of their
  // barrier packets retires until it is released below, and the ring stays
  // full for as long as that takes.
  Signal held(1);
  ASSERT_TRUE(held.ok());

  // Per-thread outcome: a submission call that returns HSA_STATUS_SUCCESS
  // queued a packet and its completion signal must eventually be waited on;
  // one that returns an error queued nothing, and waiting on its signal
  // would hang forever. Recording status per thread, rather than assuming
  // success, is the only way to join cleanly either way.
  struct Outcome {
    hsa_status_t status = HSA_STATUS_ERROR;
    std::chrono::steady_clock::duration elapsed{};
  };
  std::vector<std::unique_ptr<Signal>> completions;
  std::vector<Outcome> outcomes(kSaturatingThreads);
  std::vector<std::thread> submitters;
  for (int i = 0; i < kSaturatingThreads; ++i) {
    auto done = std::make_unique<Signal>(1);
    ASSERT_TRUE(done->ok());
    hsa_signal_t dep = held.get();
    hsa_signal_t comp = done->get();
    completions.push_back(std::move(done));
    Outcome* outcome = &outcomes[i];
    submitters.emplace_back([&dst, &src, gpu, dep, comp, outcome]() {
      const auto start = std::chrono::steady_clock::now();
      outcome->status =
          hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes, 1, &dep, comp);
      outcome->elapsed = std::chrono::steady_clock::now() - start;
    });
  }
  for (auto& t : submitters) t.join();

  // Every saturating submission call must itself have returned in bounded
  // time: this is the same property the probe call below is checked for,
  // and on an unfixed ring every one of these would still be spinning.
  for (int i = 0; i < kSaturatingThreads; ++i) {
    EXPECT_LT(outcomes[i].elapsed, kBoundedCallBudget)
        << "saturating submission " << i << " did not return in bounded time";
    EXPECT_TRUE(outcomes[i].status == HSA_STATUS_SUCCESS ||
               outcomes[i].status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
        << "saturating submission " << i << " returned unexpected status "
        << outcomes[i].status;
  }

  // Releases the held dependency after kHeldDependencyDuration so the probe
  // call below (issued before release) is proven not to have simply waited
  // out a ring that was never actually full.
  std::thread releaser([&held]() {
    std::this_thread::sleep_for(kHeldDependencyDuration);
    hsa_signal_store_relaxed(held.get(), 0);
  });

  Signal probe_done(1);
  ASSERT_TRUE(probe_done.ok());
  const auto start = std::chrono::steady_clock::now();
  hsa_status_t status = hsa_amd_memory_async_copy(dst.get(), gpu, src.get(), gpu, kCopyBytes, 0,
                                                  nullptr, probe_done.get());
  const auto elapsed = std::chrono::steady_clock::now() - start;
  releaser.join();

  // The probe's own submission call must return in bounded time regardless
  // of whether the ring opened up (HSA_STATUS_SUCCESS) or the bounded
  // timeout fired first (HSA_STATUS_ERROR_OUT_OF_RESOURCES): either is an
  // acceptable outcome post-fix, an unbounded wait is not.
  EXPECT_LT(elapsed, kBoundedCallBudget)
      << "submission on a saturated ring did not return in bounded time";
  EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
      << "submission on a saturated ring returned unexpected status " << status;

  if (status == HSA_STATUS_SUCCESS) {
    EXPECT_TRUE(BoundedWaitForZero(probe_done.get(), kCleanupWaitSeconds))
        << "probe copy was queued but never completed";
  }

  for (int i = 0; i < kSaturatingThreads; ++i) {
    if (outcomes[i].status != HSA_STATUS_SUCCESS) continue;  // nothing was queued
    EXPECT_TRUE(BoundedWaitForZero(completions[i]->get(), kCleanupWaitSeconds))
        << "saturating copy " << i << " was queued but never completed";
  }
}

void HeadOfLineBlockingTest::LazyBlitInitNotBlockedByPendingDependencyTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  DeviceBuf host_backed_src, host_backed_dst, dev_src, dev_dst;
  ASSERT_SUCCESS(host_backed_src.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(host_backed_dst.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_src.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_dst.Allocate(device_pool(), kCopyBytes, agents));

  // Held open for kHeldDependencyDuration: gates a D2H copy, which with SDMA
  // disabled constructs and uses the kernel blit before the D2D probe below
  // ever runs, leaving its BARRIER_AND pending on the shared internal queue.
  Signal held(1);
  ASSERT_TRUE(held.ok());
  Signal d2h_done(1);
  ASSERT_TRUE(d2h_done.ok());
  hsa_signal_t dep = held.get();
  hsa_status_t status = hsa_amd_memory_async_copy(host_backed_dst.get(), cpu, dev_src.get(), gpu,
                                                  kCopyBytes, 1, &dep, d2h_done.get());
  ASSERT_SUCCESS(status);

  std::thread releaser([&held]() {
    std::this_thread::sleep_for(kHeldDependencyDuration);
    hsa_signal_store_relaxed(held.get(), 0);
  });

  // First-ever same-GPU copy in this process: forces the device-to-device
  // kernel blit to construct lazily right now, while the D2H copy's
  // dependency above is still unreleased.
  Signal d2d_done(1);
  ASSERT_TRUE(d2d_done.ok());
  const auto start = std::chrono::steady_clock::now();
  status = hsa_amd_memory_async_copy(dev_dst.get(), gpu, dev_src.get(), gpu, kCopyBytes, 0,
                                     nullptr, d2d_done.get());
  const auto elapsed = std::chrono::steady_clock::now() - start;
  ASSERT_SUCCESS(status);

  EXPECT_LT(elapsed, kHeldDependencyDuration)
      << "first-use construction of the device-to-device blit waited for an "
         "unrelated caller's still-pending dependency";

  EXPECT_TRUE(BoundedWaitForZero(d2d_done.get(), kCleanupWaitSeconds))
      << "device-to-device probe copy was queued but never completed";
  releaser.join();
  EXPECT_TRUE(BoundedWaitForZero(d2h_done.get(), kCleanupWaitSeconds))
      << "device-to-host copy was queued but never completed";
}
