// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/hqd_block_model.h"

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/graphics_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/memory_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"
#include "rocjitsu/vm/soc.h"
#include "util/log.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <format>
#include <utility>

namespace rocjitsu {
namespace {

constexpr uint32_t kQueueIdBase = 0xfffe0000;

} // namespace

bool HqdBlockModel::invalidate_tlbs(uint16_t pasid) {
  return at_hub_ && at_hub_->invalidate_pasid(pasid);
}

bool HqdBlockModel::write_register(uint32_t dword, uint32_t value) {
  const uint64_t offset = uint64_t{dword} * 4;
  return std::ranges::any_of(
             hubs_, [offset](const auto *hub) { return hub->is_invalidation_request(offset); }) &&
         memory_->write_register(offset, value);
}

bool HqdBlockModel::read_register(uint32_t dword, uint32_t &value) {
  const uint64_t offset = uint64_t{dword} * 4;
  return std::ranges::any_of(
             hubs_,
             [offset](const auto *hub) { return hub->is_invalidation_acknowledgement(offset); }) &&
         memory_->read_register(offset, value);
}

HqdBlockModel::HqdBlockModel(IpRegisterWindow registers, const HqdRegisterLayout &layout)
    : IpBlockModel("hardware compute queues", std::move(registers)),
      Pm4KernelInterface(layout.kernel_packets), layout_(layout), slots_(layout.slots),
      values_(slots_.size() * (layout.last - layout.first + 1)) {}

std::span<uint32_t> HqdBlockModel::bank(uint32_t slot) {
  const auto count = layout_.last - layout_.first + 1;
  return std::span(values_).subspan(slot * count, count);
}

std::vector<RegisterClaim> HqdBlockModel::claims() const {
  return {{0, layout_.first, layout_.last - layout_.first + 1}, {0, layout_.producer_poll, 1}};
}

bool HqdBlockModel::reset() {
  std::lock_guard lock(slots_mutex_);
  std::ranges::fill(slots_, Slot{});
  std::ranges::fill(values_, 0u);
  selected_.reset();
  for (uint32_t reg = layout_.first; reg <= layout_.last; ++reg) {
    if (!registers_.define(0, reg, 0)) {
      return false;
    }
  }
  return registers_.define(0, layout_.producer_poll, 0);
}

void HqdBlockModel::select(uint32_t selector) {
  selected_ = layout_.select_slot(selector);
  const auto values = selected_ ? bank(*selected_) : std::span<uint32_t>{};
  for (uint32_t reg = layout_.first; reg <= layout_.last; ++reg) {
    (void)registers_.write(0, reg, values.empty() ? 0 : values[reg - layout_.first]);
  }
}

std::function<void()> HqdBlockModel::begin_register_write(uint64_t offset, uint32_t,
                                                          PciMemoryAccess &) {
  if (registers_.resolve(0, layout_.selector) == offset) {
    std::lock_guard lock(slots_mutex_);
    select(registers_.read(0, layout_.selector));
    return {};
  }
  if (registers_.resolve(0, layout_.producer_poll) == offset) {
    std::lock_guard lock(slots_mutex_);
    uint32_t mask = registers_.read(0, layout_.producer_poll);
    // KFD arms the slots before activating their newly programmed HQDs.
    while (mask) {
      const unsigned index = std::countr_zero(mask);
      if (index < slots_.size()) {
        slots_[index].poll_producer = true;
      }
      mask &= mask - 1;
    }
    (void)registers_.write(0, layout_.producer_poll, 0);
    return {};
  }
  const auto first = registers_.resolve(0, layout_.first);
  if (!first || offset < *first || offset - *first > (layout_.last - layout_.first) * 4) {
    return {};
  }
  std::lock_guard lock(slots_mutex_);
  if (!selected_) {
    return {};
  }
  const uint32_t reg = layout_.first + static_cast<uint32_t>((offset - *first) / 4);
  Slot &slot = slots_[*selected_];
  const uint32_t value = registers_.read(0, reg);
  bank(*selected_)[reg - layout_.first] = value;
  const uint32_t request = value & layout_.dequeue_mask;
  const bool dequeue = reg == layout_.dequeue &&
                       (request == layout_.drain_request || request == layout_.reset_request ||
                        request == layout_.save_request);
  if (slot.drain_pending && !dequeue && reg == layout_.active) {
    bank(*selected_)[reg - layout_.first] = 1;
    (void)registers_.write(0, layout_.active, 1);
    return {};
  }
  if (!dequeue && (reg != layout_.active || slot.enabled == ((value & 1u) != 0))) {
    return {};
  }

  // Revoke admission now. A dequeue must leave ACTIVE asserted until
  // the old queue and its writebacks have been retired.
  slot.enabled = !dequeue && (value & 1u) != 0;
  slot.doorbell.reset();
  slot.drain_pending = !slot.enabled && slot.handle && request != layout_.reset_request;
  if (!slot.enabled && slot.handle) {
    bank(*selected_)[layout_.active - layout_.first] = 1;
    (void)registers_.write(0, layout_.active, 1);
  }
  const uint64_t revision = ++slot.revision;
  const auto values = bank(*selected_).subspan(layout_.active - layout_.first);
  const auto read = [&](uint32_t field) { return values[field]; };
  Configuration state{.ring = amdgpu::decode_compute_hqd(read),
                      .vmid = read(amdgpu::kHqdVmid),
                      .control = read(amdgpu::kHqdControl),
                      .aql = (read(amdgpu::kHqdAqlControl) & 1u) != 0,
                      .poll_producer = std::exchange(slot.poll_producer, false)};
  state.ring.active = state.ring.active && slot.enabled;
  // Finite dispatches drain to a publication boundary on SAVE. Only RESET
  // can discard a live dispatch or an outstanding writeback.
  const auto mode = dequeue && request == layout_.reset_request
                        ? amdgpu::QueueCloseMode::ForceCancel
                        : amdgpu::QueueCloseMode::Graceful;
  return [this, index = *selected_, revision, state, mode] {
    if (update_binding(index, revision, state, mode) && wake_owner_) {
      wake_owner_();
    }
  };
}

amdgpu::QueueCloseStatus HqdBlockModel::close(amdgpu::QueueHandle handle,
                                              amdgpu::QueueCloseMode mode) {
  if (!handle) {
    return amdgpu::QueueCloseStatus::Closed;
  }
  const auto result = soc_->queue_registry().unregister_queue(handle, mode);
  return result.found ? result.status : amdgpu::QueueCloseStatus::Closed;
}

bool HqdBlockModel::update_binding(uint32_t index, uint64_t revision, Configuration state,
                                   amdgpu::QueueCloseMode mode) {
  const std::lock_guard binding_lock(binding_mutex_);
  Slot &slot = slots_[index];
  amdgpu::QueueHandle old;
  {
    const std::lock_guard lock(slots_mutex_);
    if (slot.revision != revision) {
      return false;
    }
    old = slot.handle;
  }
  // A concurrent CP fetch can require the transport. Register and retire
  // with no lock needed by the BAR or by the CP held here.
  const auto closed = close(old, mode);
  if (closed == amdgpu::QueueCloseStatus::Busy) {
    const std::lock_guard lock(slots_mutex_);
    return slot.revision == revision && slot.drain_pending;
  }
  if (closed != amdgpu::QueueCloseStatus::Closed) {
    const std::lock_guard lock(slots_mutex_);
    if (slot.revision == revision) {
      slot.drain_pending = false;
    }
    util::Logger::warn(std::format("{}: could not release HQD {}", registers_.owner(), index));
    return false;
  }
  const auto handle = state.ring.active ? bind(index, state) : amdgpu::QueueHandle{};
  const std::lock_guard lock(slots_mutex_);
  // A later transition will release a superseded handle under binding_mutex_.
  slot.handle = handle;
  if (slot.revision != revision) {
    return false;
  }
  slot.drain_pending = false;
  if (handle) {
    slot.doorbell = state.ring.doorbell_offset;
  } else {
    slot.enabled = false;
    bank(index)[layout_.active - layout_.first] = 0;
    if (selected_ == index) {
      (void)registers_.write(0, layout_.active, 0);
    }
  }
  return false;
}

amdgpu::QueueHandle HqdBlockModel::bind(uint32_t slot, const Configuration &state) {
  const auto &ring = state.ring;
  const auto layout = amdgpu::queue_ring_layout_from_dwords(
      ring.ring_base, ring.ring_dwords, ring.read_pointer_address, ring.write_pointer_address);
  if (!soc_ || !ring.active || !layout) {
    return {};
  }

  const auto vmid = state.vmid;
  const bool aql = state.aql;
  const uint32_t control = state.control;
  const amdgpu::QueuePacketFormat format =
      aql ? amdgpu::QueuePacketFormat::Aql : amdgpu::QueuePacketFormat::Pm4;
  amdgpu::Pm4PacketCallbacks callbacks;
  if (vmid == 0) {
    if (aql || (control & layout_.kernel_queue_mask) != layout_.kernel_queue_mask) {
      return {};
    }
    callbacks.kernel_interface = this;
    callbacks.write_uconfig_register = [this](uint64_t dword, uint32_t value) {
      return write_gc_scratch_register(registers_, dword, value)
                 ? amdgpu::Pm4RegisterWriteStatus::Complete
                 : amdgpu::Pm4RegisterWriteStatus::Rejected;
    };
  } else if (!at_hub_ || (control & layout_.privileged_queue_bit)) {
    return {};
  }

  std::optional<amdgpu::QueueRegistrationRequest> request =
      soc_->make_compute_request(slot, format, *layout, std::move(callbacks));
  if (!request) {
    return {};
  }
  request->doorbell = {.offset = ring.doorbell_offset,
                       .last_value = UINT64_MAX,
                       .poll_producer = state.poll_producer};
  request->identity = {.address_space = {},
                       .process_id = vmid,
                       .process_identity_kind = amdgpu::ProcessIdentityKind::Vmid,
                       .queue_id = kQueueIdBase | slot};
  if (vmid == 0) {
    request->identity.address_space = soc_->gpu_vm().gart_address_space();
  } else {
    // Shader apertures and cache tags use the hardware VMID. IH supplies the PASID.
    request->identity.address_space = at_hub_->bind_queue(vmid).address_space;
    if (!request->identity.address_space) {
      return {};
    }
    request->identity.interrupt_sink = at_hub_->interrupt_sink();
  }
  const amdgpu::QueueHandle handle = soc_->queue_registry().register_queue(*request);
  if (!handle) {
    util::Logger::warn(std::format("{}: rejected HQD {} VMID {}", registers_.owner(), slot, vmid));
  }
  util::Logger::vm([&](auto &os) {
    os << std::format("{}: HQD {} VMID {} {} ring={:#x} rptr={:#x} wptr={:#x} doorbell={:#x}",
                      registers_.owner(), slot, vmid, aql ? "AQL" : "PM4", ring.ring_base,
                      ring.read_pointer_address, ring.write_pointer_address, ring.doorbell_offset);
  });
  return handle;
}

amdgpu::QueueHandle HqdBlockModel::doorbell_queue(uint64_t byte_offset) const {
  const std::lock_guard lock(slots_mutex_);
  for (const auto &slot : slots_) {
    if (slot.doorbell == byte_offset) {
      return slot.handle;
    }
  }
  return {};
}

DoorbellDisposition HqdBlockModel::submit(amdgpu::QueueHandle queue, uint64_t value,
                                          std::size_t width) {
  if (!queue || !soc_ || (width != 4 && width != 8)) {
    return DoorbellDisposition::Ignored;
  }
  const auto result = soc_->queue_registry().submit_producer(queue, value);
  if (!result.found) {
    return DoorbellDisposition::Ignored;
  }
  return amdgpu::doorbell_disposition(result.status);
}

bool HqdBlockModel::retry_dequeues() {
  bool pending = false;
  for (uint32_t index = 0; index < slots_.size(); ++index) {
    uint64_t revision;
    {
      const std::lock_guard lock(slots_mutex_);
      if (!slots_[index].drain_pending) {
        continue;
      }
      revision = slots_[index].revision;
    }
    pending |= update_binding(index, revision, {}, amdgpu::QueueCloseMode::Graceful);
  }
  return pending;
}

bool HqdBlockModel::teardown_queues() {
  const std::lock_guard binding_lock(binding_mutex_);
  bool complete = true;
  for (auto &slot : slots_) {
    amdgpu::QueueHandle handle;
    {
      const std::lock_guard lock(slots_mutex_);
      slot.doorbell.reset();
      handle = slot.handle;
    }
    if (close(handle, amdgpu::QueueCloseMode::ForceCancel) == amdgpu::QueueCloseStatus::Closed) {
      const std::lock_guard lock(slots_mutex_);
      slot.handle = {};
    } else {
      complete = false;
    }
  }
  return complete;
}

} // namespace rocjitsu
