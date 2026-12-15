# Run a gfx950 guest with local peers

This check boots the stock AMDGPU driver, initializes ROCr and runs a HIP
kernel on each GPU. Each requester reaches the previous GPU in a ring.
The kernel performs a successful and an unsuccessful system-scope CAS32,
adds a value wider than 32 bits with ADD64 and stores all three original
values in peer memory. The owner checks the results and an adjacent guard
word after peer access is disabled. The payload uses ordinary `hipMalloc`.
It also checks that HIP reports a positive L2 size on every GPU. Iris uses
this value when selecting a matrix multiplication kernel.

The probe times each launch with HIP events and requires a finite, positive
duration. ROCr calibrates event timestamps using KFD clock samples. On
gfx950, each capture latches the same 100 MHz clock that the command
processor uses for profiling. In functional mode this clock advances with
host time.

The functional MI350X profile exposes one XCC, one AID and two PCIe SDMA
engines. The driver programs the compute queues and user SDMA rings directly.
Use CPU page-table updates, direct firmware loading and the compute-only
IP mask below. These settings exercise KFD with hardware scheduling, power
management and GPU recovery disabled. Disable compute wave save and restore
(CWSR) for direct scheduling on gfx942 and gfx950. These profiles drain
resident work and publish its read pointer before releasing an HQD. They
do not serialize a partially executed wave into a guest context-save area.

## Prepare the payload

Start in the rocjitsu source directory with a [VFIO build](qemu-vfio.md#build-the-vfio-user-server).
Follow the [system CTS guest recipe](https://github.com/ROCm/rocjitsu-test-corpus/blob/bddf3ee6fd3a94d8da1791f54de3273ff5a22094/corpus/system-cts/guest/README.md)
through the stock image build. Use its `CORPUS`, `GUEST_WORK` and `guest_sdk`
paths. The commands use Bash, Python 3, GNU cpio and gzip. Change `n` to
`8` for the eight-GPU check.

```bash
set -euo pipefail
n=2
mkdir -p tmp
work=$(mktemp -d "$PWD/tmp/g950.XXXXXX")
overlay=$work/overlay
mkdir -p "$overlay/lib/firmware/amdgpu"
"$guest_sdk/lib/llvm/bin/amdclang++" -x hip --rocm-path="$guest_sdk" \
  --offload-arch=gfx950 -O2 tests/vmm/hip_peer_atomics.hip -o "$overlay/probe"
```

Use the CTS synthetic header fixtures only inside the emulation image.
The driver parses the headers, and the simulator implements the queue
protocols without executing their sentinel payload. The RLC v2 fixture
has the same extension layout. MEC and SDMA use v1 headers with empty
jump tables. The revision stays at 1, so the driver can warn that MEC
does not support SDMA queue counters at teardown.
The stock driver also logs `Unsupported on sched_policy: 2` when releasing
the process in this mode. Check the kernel results and the server log
for queue faults separately.

```bash
guest="$CORPUS/corpus/system-cts/guest"
PYTHONPATH="$guest" python3 -B - "$work" "$n" <<'PY'
import itertools
import json
from pathlib import Path
import struct
import sys

from firmware_fixtures import (
    FIXED_HEADER_BYTES, SENTINEL, common_header, padded_header, rlc_fixture,
)

work = Path(sys.argv[1])
n = int(sys.argv[2])
fw = work / "overlay/lib/firmware/amdgpu"
rlc = bytearray(rlc_fixture())
struct.pack_into("<HH", rlc, 12, 9, 5)  # IP major and minor
(fw / "gc_9_5_0_rlc.bin").write_bytes(rlc)
payload = struct.pack("<I", SENTINEL)
for name, major, minor, size in (("gc_9_5_0_mec", 9, 5, 44), ("sdma_4_4_5", 4, 4, 48)):
    header = common_header(
        total_size=FIXED_HEADER_BYTES + len(payload), header_size=size,
        header_major=1, header_minor=0, ip_major=major, ip_minor=minor,
        ucode_size=len(payload), ucode_offset=FIXED_HEADER_BYTES, payload=payload,
    )
    (fw / f"{name}.bin").write_bytes(padded_header(header, bytes(size - len(header))) + payload)

config = json.loads(Path("configs/gfx950_mi350x_kmd_2gpu.json").read_text())
gpu = config["vm"]["gpu"]
gpu.pop("num_gpus")
gpu["pci"] = {"vram_aperture_bytes": 1 << 30}
config["local_node"] = "node0"
config["system"] = {
    "nodes": [{"id": "node0", "gpus": [
        {"id": f"g{i}", "gpu_id": 0x9500 + i, "unique_id": 0x9501 + i,
         "location_id": (3 + i) << 8, "drm_render_minor": 128 + i}
        for i in range(n)
    ]}],
    "endpoints": [{"id": f"e{i}", "kind": "gpu", "gpu": f"g{i}"} for i in range(n)],
    "links": [
        {"src": f"e{i}", "dst": f"e{j}", "link_class": "infinity_fabric"}
        for i, j in itertools.combinations(range(n), 2)
    ],
    "coherence_domains": [{"id": "local", "gpus": [f"g{i}" for i in range(n)]}],
}
(work / "config.json").write_text(json.dumps(config, indent=2))
PY
```

The explicit links give every pair a unique functional route. The guest
sees PCIe peers under a common switch. Its driver builds the KFD topology.

## Boot the stock image

Reuse the stock image's module loader and library paths. Append a second
initramfs archive with the gfx950 payload, fixtures and a dedicated entry
point. This leaves the CTS image and its gfx1250 tests intact.

```bash
sed -n '1,/^export LD_LIBRARY_PATH=/p' "$guest/hip_owner_peer_refetch_init" > "$overlay/init"
cat >> "$overlay/init" <<'SH'
trap 'poweroff -f' EXIT
timeout -s KILL 300 /probe
sleep 4
SH
chmod +x "$overlay/init"
cp "$GUEST_WORK/images/peer.cpio.gz" "$work/peer.cpio.gz"
(cd "$overlay" && find . -print0 | cpio --quiet --null -o -H newc | gzip -1) >> "$work/peer.cpio.gz"

sockets=()
for ((i=0; i<n; ++i)); do sockets+=(--socket "$work/run/$i"); done
timeout --foreground 360s python3 scripts/run-vfio-guest.py \
  --qemu "$GUEST_WORK/base/qemu/bin/qemu-system-x86_64" \
  --kernel "$GUEST_WORK/base/vmlinuz" --initramfs "$work/peer.cpio.gz" \
  --rocjitsu build-vfio/tools/rocjitsu/rocjitsu --config "$work/config.json" \
  --output "$work/run" "${sockets[@]}" --accel tcg --smp 2 --memory 12G \
  --p2v-switch-topology --p2v-atomic-root \
  --append "console=ttyS0 rdinit=/init panic=-1 amdgpu.discovery=1 amdgpu.emu_mode=1 \
amdgpu.fw_load_type=0 amdgpu.vm_update_mode=3 amdgpu.vramlimit=1024 \
amdgpu.gpu_recovery=0 amdgpu.ip_block_mask=0x1f amdgpu.dpm=0 amdgpu.cg_mask=0 \
amdgpu.sched_policy=2 amdgpu.num_kcq=0 amdgpu.cwsr_enable=0" \
  --expect-log "peer atomics PASS on $n GPUs" --reject-log 'Kernel panic'
```

Check `$work/run/guest.log` for one result per GPU. GC-info 2.1 supplies
the configured L1 per CU and L2 per XCD in KiB. HIP should report
4,194,304 bytes of L2 for this single-XCD profile. CAS32 should return
5 then 8. ADD64 should return `0x3100000007`. Each owner should read
`8 0xfee1face 0x3200000008`. This probe isolates the peer memory path.
Iris copy-engine workloads also need the [XIO guest setup](qemu-vfio.md#iris-sdma-queues-in-a-guest).
