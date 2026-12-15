// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"

#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "util/log.h"

#include <bit>
#include <format>
#include <memory>
#include <utility>

namespace rocjitsu {
AtHubBlockModel::AtHubBlockModel(IpRegisterWindow registers, const AtHubRegisterLayout &layout)
    : IpBlockModel("direct address translation hub", std::move(registers)), layout_(layout),
      contexts_(std::bit_width(layout.vmid_status_mask)), revisions_(contexts_.size()) {}

std::vector<RegisterClaim> AtHubBlockModel::claims() const {
  return {{0, layout_.status, 1}, {0, layout_.mapping, static_cast<uint32_t>(contexts_.size())}};
}

void AtHubBlockModel::attach(amdgpu::GpuVm *vm, PciMemoryAccess *memory,
                             amdgpu::InterruptSink sink) {
  vm_ = vm;
  memory_ = memory;
  sink_ = std::move(sink);
}

bool AtHubBlockModel::reset() {
  if (!teardown()) {
    return false;
  }
  status_ = 0;
  for (uint32_t vmid = 0; vmid < contexts_.size(); ++vmid) {
    if (!registers_.define(0, layout_.mapping + vmid, 0)) {
      return false;
    }
  }
  return registers_.define(0, layout_.status, 0);
}

std::function<void()> AtHubBlockModel::begin_register_write(uint64_t offset, uint32_t value,
                                                            PciMemoryAccess &) {
  if (registers_.resolve(0, layout_.status) == offset) {
    std::lock_guard lock(status_mutex_);
    status_ &= ~value;
    (void)registers_.write(0, layout_.status, status_);
    return {};
  }
  const auto first = registers_.resolve(0, layout_.mapping);
  if (!first || offset < *first || offset - *first >= contexts_.size() * 4) {
    return {};
  }
  const uint32_t vmid = static_cast<uint32_t>((offset - *first) / 4);
  const uint16_t pasid = (value & layout_.valid) ? static_cast<uint16_t>(value) : 0;
  std::lock_guard lock(status_mutex_);
  status_ &= ~(1u << vmid);
  (void)registers_.write(0, layout_.status, status_);
  return [this, vmid, pasid, revision = ++revisions_[vmid]] { map(vmid, pasid, revision); };
}

void AtHubBlockModel::map(uint32_t vmid, uint16_t pasid, uint64_t revision) {
  std::lock_guard lock(mutex_);
  {
    std::lock_guard status_lock(status_mutex_);
    if (revisions_[vmid] != revision) {
      return;
    }
  }
  auto &context = contexts_[vmid];
  if (pasid != context.binding.pasid) {
    // A live queue must never be retargeted to another process by a
    // mapping write. Do not acknowledge a change while it pins the root.
    if (context.binding.address_space &&
        !vm_->unregister_address_space(context.binding.address_space)) {
      std::lock_guard status_lock(status_mutex_);
      if (revisions_[vmid] == revision) {
        (void)registers_.write(0, layout_.mapping + vmid, layout_.valid | context.binding.pasid);
      }
      util::Logger::warn(std::format("{}: VMID {} is still in use", registers_.owner(), vmid));
      return;
    }
    context = {};
    context.binding.pasid = pasid;
  }
  std::lock_guard status_lock(status_mutex_);
  if (revisions_[vmid] != revision) {
    return;
  }
  status_ |= 1u << vmid;
  (void)registers_.write(0, layout_.status, status_);
}

void AtHubBlockModel::stage_root(uint32_t vmid, uint64_t root) {
  std::lock_guard lock(mutex_);
  if (vmid > 0 && vmid < contexts_.size()) {
    contexts_[vmid].root = root;
  }
}

bool AtHubBlockModel::publish_locked(uint32_t vmid) {
  auto &context = contexts_[vmid];
  const uint16_t pasid = context.binding.pasid;
  auto &handle = context.binding.address_space;
  // A flush can precede the first queue, or follow the last unmap.
  if (!pasid || (!context.root && !handle)) {
    return true;
  }
  if (!context.root || !vm_ || !memory_) {
    return false;
  }
  if (handle && context.root == context.published_root) {
    return vm_->invalidate(handle, amdgpu::GpuVm::Invalidation::ProcessTlbFlush);
  }
  auto physical = std::make_shared<PciPhysicalMemoryAccess>(*memory_);
  if (!handle) {
    handle = vm_->register_unrouted_gfx_address_space(
        vmid, context.root, std::move(physical),
        [sink = sink_, vmid](uint64_t address, amdgpu::VmAccessKind access) {
          sink.report_vm_fault(vmid, address, access);
        });
    if (!handle) {
      return false;
    }
  } else if (!vm_->replace_gfx_address_space_root(handle, context.root, std::move(physical))) {
    return false;
  }
  context.published_root = context.root;
  util::Logger::vm([&](auto &os) {
    os << std::format("{}: published VMID {} PASID {} root={:#x}", registers_.owner(), vmid, pasid,
                      context.root);
  });
  return true;
}

bool AtHubBlockModel::invalidate_vmid(uint32_t vmid) {
  std::lock_guard lock(mutex_);
  return vmid > 0 && vmid < contexts_.size() && publish_locked(vmid);
}

bool AtHubBlockModel::invalidate_pasid(uint16_t pasid) {
  std::lock_guard lock(mutex_);
  for (uint32_t vmid = 1; vmid < contexts_.size(); ++vmid) {
    if (contexts_[vmid].binding.pasid == pasid && !publish_locked(vmid)) {
      return false;
    }
  }
  return true;
}

AtHubBlockModel::Binding AtHubBlockModel::bind_queue(uint32_t vmid) {
  std::lock_guard lock(mutex_);
  if (!vmid || vmid >= contexts_.size()) {
    return {};
  }
  const auto &binding = contexts_[vmid].binding;
  if (!binding.address_space && !publish_locked(vmid)) {
    return {};
  }
  return binding;
}

bool AtHubBlockModel::teardown() {
  std::lock_guard lock(mutex_);
  bool complete = true;
  for (auto &context : contexts_) {
    if (context.binding.address_space &&
        !vm_->unregister_address_space(context.binding.address_space)) {
      complete = false;
    } else {
      context = {};
    }
  }
  return complete;
}

} // namespace rocjitsu
