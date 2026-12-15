// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_word_wait.h
/// @brief Interruptible waits on process-local synchronization words.

#pragma once

#include <atomic>
#include <cstdint>
#include <ctime>

namespace rocjitsu {

/// @brief Park a thread only while the word still has its expected value.
/// @details A word must outlive its waiters. Notifications are hints. The
/// caller rechecks its predicate on return.
class HostWordWait {
public:
  /// @brief Wait for a generation change, signal or absolute monotonic deadline.
  /// @returns Zero to recheck the predicate, or a positive errno.
  [[nodiscard]] static int wait_until(const std::atomic<uint32_t> &word, uint32_t expected,
                                      const timespec *deadline);

  /// @brief ConditionalWakeSpinlock policy with a bounded relative timeout.
  static void wait(const std::atomic<uint32_t> &word, uint32_t expected, long timeout_ns);
  static void wake(const std::atomic<uint32_t> &word);
};

} // namespace rocjitsu
