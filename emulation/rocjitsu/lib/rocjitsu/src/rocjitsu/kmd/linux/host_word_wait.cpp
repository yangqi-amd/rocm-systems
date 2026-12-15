// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/kmd/linux/host_word_wait.h"
#include "rocjitsu/kmd/linux/libc_passthrough.h"

#include <array>
#include <cerrno>
#include <csignal>
#include <mutex>
#include <poll.h>
#include <pthread.h>
#include <semaphore.h>

namespace rocjitsu {
namespace {

using Word = std::atomic<uint32_t>;

// Keep the backing locks small. Only a parked thread needs a semaphore.
// Locks hashing to the same bucket share registration, never notifications.
class WaitBucket {
public:
  int wait(const Word &word, uint32_t expected, const timespec *deadline) {
    // Wine can call pthread_exit from a signal handler. Defer delivery while
    // taking the bucket lock or changing native cleanup ownership. Restore
    // the caller's mask for the sleep so a signal can still interrupt it.
    sigset_t blocked, previous;
    sigfillset(&blocked);
    int error = pthread_sigmask(SIG_SETMASK, &blocked, &previous);
    if (error != 0) {
      return error;
    }
    Waiter waiter{this, &word};
    if (sem_init(&waiter.event, 0, 0) != 0) {
      error = errno;
      pthread_sigmask(SIG_SETMASK, &previous, nullptr);
      return error;
    }
    pthread_cleanup_push(remove_waiter, &waiter);
    bool registered;
    {
      std::lock_guard lock(mutex_);
      registered = word.load(std::memory_order_acquire) == expected;
      if (registered) {
        waiter.next = first_;
        first_ = &waiter;
      }
    }
    if (registered) {
      pthread_sigmask(SIG_SETMASK, &previous, nullptr);
      const int result =
          deadline ? libc_passthrough().sem_clockwait(&waiter.event, CLOCK_MONOTONIC, deadline)
                   : sem_wait(&waiter.event);
      if (result < 0) {
        error = errno;
      }
      pthread_sigmask(SIG_SETMASK, &blocked, nullptr);
    }
    // Keep native cleanup registered until the stack entry is unlinked.
    remove_waiter(&waiter);
    pthread_cleanup_pop(0);
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    return error;
  }

  void wake(const Word &word) {
    // A native signal handler can exit the thread while it owns this mutex.
    sigset_t blocked, previous;
    sigfillset(&blocked);
    if (pthread_sigmask(SIG_SETMASK, &blocked, &previous) != 0) {
      return;
    }
    {
      std::lock_guard lock(mutex_);
      for (Waiter *waiter = first_; waiter; waiter = waiter->next) {
        if (waiter->word == &word && !waiter->posted) {
          // A post before the waiter enters libc remains pending. Post only
          // once so a later wake can select a different waiter.
          waiter->posted = true;
          sem_post(&waiter->event);
          break;
        }
      }
    }
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
  }

private:
  struct Waiter {
    WaitBucket *bucket;
    const Word *word;
    sem_t event{};
    Waiter *next = nullptr;
    bool posted = false;
  };

  static void remove_waiter(void *argument) {
    auto &waiter = *static_cast<Waiter *>(argument);
    std::lock_guard lock(waiter.bucket->mutex_);
    for (Waiter **link = &waiter.bucket->first_; *link; link = &(*link)->next) {
      if (*link == &waiter) {
        *link = waiter.next;
        break;
      }
    }
    sem_destroy(&waiter.event);
  }

  std::mutex mutex_;
  Waiter *first_ = nullptr;
};

WaitBucket &bucket_for(const Word &word) {
  static constinit std::array<WaitBucket, 256> buckets;
  const uintptr_t index = reinterpret_cast<uintptr_t>(&word) / alignof(Word);
  return buckets[(index ^ (index >> 8)) % buckets.size()];
}

timespec after(timespec now, long timeout_ns) {
  constexpr long kSecondNs = 1'000'000'000;
  now.tv_nsec += timeout_ns;
  now.tv_sec += now.tv_nsec / kSecondNs;
  now.tv_nsec %= kSecondNs;
  return now;
}

// Older libc releases have only realtime semaphore deadlines. Recheck the
// word at bounded intervals so wall-clock adjustments cannot strand a waiter.
int wait_without_clockwait(const Word &word, uint32_t expected, const timespec &deadline) {
  constexpr long kPollNs = 2'000'000;
  timespec now{};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    return errno;
  }
  const timespec next = after(now, kPollNs);
  const bool last = next.tv_sec > deadline.tv_sec ||
                    (next.tv_sec == deadline.tv_sec && next.tv_nsec >= deadline.tv_nsec);
  const int error =
      clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, last ? &deadline : &next, nullptr);
  if (error != 0) {
    return error;
  }
  return last && word.load(std::memory_order_acquire) == expected ? ETIMEDOUT : 0;
}

} // namespace

int HostWordWait::wait_until(const Word &word, uint32_t expected, const timespec *deadline) {
  // DRM ioctls are interruptible without being pthread cancellation points.
  // ppoll releases the signal mask atomically with the sleep. A signal raised
  // during setup must interrupt even a wait with no deadline.
  ScopedCancellationDisable guard;
  sigset_t blocked, previous;
  sigfillset(&blocked);
  int error = pthread_sigmask(SIG_SETMASK, &blocked, &previous);
  if (error != 0) {
    return error;
  }
  constexpr long kPollNs = 2'000'000;
  while (word.load(std::memory_order_acquire) == expected) {
    timespec slice{0, kPollNs};
    if (deadline) {
      timespec now{};
      if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        error = errno;
        break;
      }
      if (now.tv_sec > deadline->tv_sec ||
          (now.tv_sec == deadline->tv_sec && now.tv_nsec >= deadline->tv_nsec)) {
        error = ETIMEDOUT;
        break;
      }
      const timespec next = after(now, kPollNs);
      if (next.tv_sec > deadline->tv_sec ||
          (next.tv_sec == deadline->tv_sec && next.tv_nsec > deadline->tv_nsec)) {
        slice.tv_nsec =
            (deadline->tv_sec - now.tv_sec) * 1'000'000'000L + deadline->tv_nsec - now.tv_nsec;
      }
    }
    // A generation change wakes all DRM waiters on the next bounded check,
    // including clients at their descriptor limit.
    if (ppoll(nullptr, 0, &slice, &previous) < 0) {
      error = errno;
      break;
    }
  }
  pthread_sigmask(SIG_SETMASK, &previous, nullptr);
  return error;
}

void HostWordWait::wait(const Word &word, uint32_t expected, long timeout_ns) {
  timespec now{};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    return;
  }
  const timespec deadline = after(now, timeout_ns);
  ScopedCancellationDisable guard;
  const auto &host = libc_passthrough();
  if (!host.ready() || !host.sem_clockwait) {
    (void)wait_without_clockwait(word, expected, deadline);
  } else {
    (void)bucket_for(word).wait(word, expected, &deadline);
  }
}

void HostWordWait::wake(const Word &word) { bucket_for(word).wake(word); }

} // namespace rocjitsu
