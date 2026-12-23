// SPDX-License-Identifier: MIT
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/eventfd.h>
#include "virtio_gpu.h"

static struct virtio_gpu_shmem shmem;
static unsigned submissions;
static unsigned context_attempts;
static bool copy_fault;

int __wrap_drmIoctl(int fd, unsigned long request, void* arg) {
  if (request == DRM_IOCTL_VIRTGPU_CONTEXT_INIT) {
    ++context_attempts;
    errno = ENODEV;
    return -1;
  }
  struct drm_virtgpu_execbuffer* eb = arg;
  struct virtio_gpu_ccmd_req* req = (void*)(uintptr_t)eb->command;
  ++submissions;
  if (request != DRM_IOCTL_VIRTGPU_EXECBUFFER || eb->size != sizeof(*req) ||
      req->cmd != submissions) {
    errno = EINVAL;
    return -1;
  }
  if (submissions == 1) {
    errno = ENOMEM;
    return -1;
  }
  shmem.base.seqno = req->seqno;
  if (submissions == 3 && copy_fault) {
    errno = EFAULT;
    return -1;
  }
  /* Simulate a missing out-fence on the third submission. */
  eb->fence_fd = submissions == 2 ? eventfd(1, EFD_CLOEXEC) : -1;
  return 0;
}

int main(int argc, char** argv) {
  copy_fault = argc == 2 && !strcmp(argv[1], "copy-fault");
  struct virtio_gpu_ccmd_req buffer[2];
  struct virtio_gpu_device gpu = {
      .shmem = &shmem, .reqbuf = (uint8_t*)buffer, .eb_lock = PTHREAD_MUTEX_INITIALIZER};
  struct virtio_gpu_ccmd_req req = {.cmd = 1, .len = sizeof(req)};
  if (virtio_gpu_exec_cmd(&gpu, &req, true) != -ENOMEM || gpu.transport_error ||
      gpu.reqbuf_len || gpu.reqbuf_cnt) {
    fprintf(stderr, "Rejected submission retained state\n");
    return 1;
  }
  req.cmd = 2;
  /* A fresh open must still reach CONTEXT_INIT after ENOMEM. */
  if (virtio_gpu_init(-1, 0) || context_attempts != 1) return 1;
  if (virtio_gpu_exec_cmd(&gpu, &req, true) || submissions != 2) {
    fprintf(stderr, "Next command failed or replayed a rejected command\n");
    return 1;
  }
  req.cmd = 3;
  int expected = copy_fault ? -EFAULT : -EPROTO;
  if (virtio_gpu_exec_cmd(&gpu, &req, true) != expected ||
      virtio_gpu_exec_cmd(&gpu, &req, true) != expected || submissions != 3 ||
      virtio_gpu_init(-1, 0) || context_attempts != 1) {
    fprintf(stderr, "Uncertain completion did not contain the transport\n");
    return 1;
  }
  pthread_mutex_destroy(&gpu.eb_lock);
  return 0;
}
