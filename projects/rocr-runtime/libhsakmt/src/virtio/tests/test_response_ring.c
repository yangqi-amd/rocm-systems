// SPDX-License-Identifier: MIT
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

#include "hsakmt/hsakmt_virtio.h"
#include "hsakmt_virtio_device.h"

static pthread_barrier_t barrier;
static _Thread_local unsigned version;
static _Thread_local HsaVersionInfo* destination;
static _Thread_local int released_before_copy;
static int reader_ready;

void __real_virtio_gpu_release_rsp(struct virtio_gpu_rsp_slot* slot);

/* Observe the actual cleanup boundary even after the mock has returned. */
void __wrap_virtio_gpu_release_rsp(struct virtio_gpu_rsp_slot* slot) {
  if (!released_before_copy && destination && slot->gpu &&
      destination->KernelInterfaceMajorVersion != version) {
    fprintf(stderr, "Expected version %u at release, got %u\n", version,
            destination->KernelInterfaceMajorVersion);
    released_before_copy = 1;
  }
  __real_virtio_gpu_release_rsp(slot);
}

/* Pause the first reader after completion, before it consumes the reply. */
int __wrap_virtio_gpu_exec_cmd(struct virtio_gpu_device* gpu,
                              struct virtio_gpu_ccmd_req* req, bool sync) {
  struct vhsakmt_ccmd_query_info_rsp* rsp = (void*)(gpu->rsp_mem + req->rsp_off);
  rsp->ret = 0;
  rsp->kfd_version.KernelInterfaceMajorVersion = version;
  if (version == 1) {
    reader_ready = 1;
    pthread_barrier_wait(&barrier);
    pthread_barrier_wait(&barrier);
  }
  return 0;
}

static int check_version(unsigned expected) {
  HsaVersionInfo info = {0};
  version = expected;
  destination = &info;
  HSAKMT_STATUS status = vhsaKmtGetVersion(&info);
  destination = NULL;
  return status || released_before_copy || info.KernelInterfaceMajorVersion != expected;
}

static void* slow_reader(void* result) {
  *(int*)result = check_version(1);
  /* Wake the main thread if the call failed before reaching the transport. */
  if (!reader_ready) pthread_barrier_wait(&barrier);
  return NULL;
}

static int check_exhaustion(struct vhsakmt_device* dev) {
  VHSAKMT_RSP_SLOT(full);
  struct vhsakmt_ccmd_req req = {0};
  struct vhsakmt_ccmd_rsp* rsp =
      vhsakmt_alloc_rsp(&full, dev, &req, dev->vgdev->rsp_mem_len);
  if (!rsp) return 1;
  HsaVersionInfo info = {0};
  HSAKMT_STATUS status = vhsaKmtGetVersion(&info);
  if (status != (HSAKMT_STATUS)-ENOMEM) {
    fprintf(stderr, "Expected -ENOMEM on exhaustion, got %d\n", (int)status);
    return 1;
  }
  return rsp->len != dev->vgdev->rsp_mem_len;
}

int main(void) {
  _Alignas(8) uint8_t replies[2 * VHSA_ALIGN_UP(sizeof(struct vhsakmt_ccmd_query_info_rsp), 8)];
  struct virtio_gpu_device gpu = {
      .rsp_mem = replies, .rsp_mem_len = sizeof(replies), .rsp_lock = PTHREAD_MUTEX_INITIALIZER};
  struct vhsakmt_device dev = {.vgdev = &gpu, .owner_pid = getpid()};
  dev_list = &dev;
  pthread_t reader;
  int failed = 0, slow_failed = 0;
  if (pthread_barrier_init(&barrier, NULL, 2)) return 1;
  if (pthread_create(&reader, NULL, slow_reader, &slow_failed)) {
    pthread_barrier_destroy(&barrier);
    pthread_mutex_destroy(&gpu.rsp_lock);
    return 1;
  }
  pthread_barrier_wait(&barrier);
  if (reader_ready) {
    for (unsigned i = 2; i < 100; ++i) failed |= check_version(i);
    pthread_barrier_wait(&barrier);
  } else {
    fprintf(stderr, "Slow reader failed before submission\n");
    failed = 1;
  }
  if (pthread_join(reader, NULL)) return 1;
  failed |= check_exhaustion(&dev);
  failed |= check_version(100);
  failed |= gpu.active_rsps != NULL;
  pthread_barrier_destroy(&barrier);
  pthread_mutex_destroy(&gpu.rsp_lock);
  if (reader_ready && slow_failed) fprintf(stderr, "Slow reader returned an invalid reply\n");
  return failed || slow_failed;
}
