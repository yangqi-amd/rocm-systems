// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file host_process.h
/// @brief Process identity and private child processes for the Linux driver.

#pragma once

#include "rocjitsu/kmd/linux/libc_passthrough.h"

namespace rocjitsu {

/// @brief Observe one process through an owned pidfd or a pinned procfs stat file.
class HostProcessMonitor {
public:
  /// @brief Pin a live process, optionally returning its matching procfs directory.
  /// @returns Zero on success or a negative errno. Failure leaves the monitor unchanged.
  [[nodiscard]] int pin(pid_t pid, UniqueDriverFd *directory = nullptr);

  /// @returns One for an exited group, zero while live, or a negative errno.
  [[nodiscard]] int is_exited() const;

  /// @brief Borrow the process handle for pidfs metadata, or -1 if unavailable.
  [[nodiscard]] int pidfd() const { return proc_stat_ ? -1 : descriptor_.get(); }

private:
  UniqueDriverFd descriptor_;
  bool proc_stat_ = false;
};

/// @returns The tracer PID from a pinned procfs directory, or a negative errno.
int proc_tracer_pid(int directory);

/// @brief Size of one private stack supplied to clone_host_process().
inline constexpr size_t kHostChildStackSize = 256 * 1024;

/// @brief Start a child with its own address space using libc's clone callback.
/// @details The caller owns the stack and may release its copy on return.
/// Supply @p pidfd when passing CLONE_PIDFD.
pid_t clone_host_process(int (*entry)(void *), void *stack, int flags, void *argument,
                         int *pidfd = nullptr);

} // namespace rocjitsu
