"""Hardware probe shared by the CLI, auto_pipeline and the GPU pipeline.

GPU memory is recorded per device (name and total VRAM in MiB) so that tiering and
batch suggestions depend on real capacity, not merely on the presence of a GPU.
Rust binaries are CPU-only; `auto_batch(device="cpu")` sizes their batch from RAM
tiers, while `auto_batch(device="gpu")` sizes a torch micro-batch from VRAM.
"""
import os
import subprocess
from typing import Dict, List, Optional

MIB = 1024 * 1024
# Thresholds are in MiB. A Tesla T4 reports ~15360 MiB, so the "high" bar must sit below that.
HIGH_VRAM_MB = 14000
MID_VRAM_MB = 8000
XL_VRAM_MB = 20000        # 24 GB-class cards and up


def detect_ram_mb() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullExtendedVirtual", ctypes.c_uint64),
            ]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.ullTotalPhys // MIB)
    except Exception:
        pass
    return 0


def detect_available_ram_mb() -> int:
    """MemAvailable in MiB (Linux). Falls back to total RAM when unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return detect_ram_mb()


def spill_budget_mb() -> int:
    """RAM budget for memory builds when a spill directory is set: half of available RAM."""
    return max(64, detect_available_ram_mb() // 2)


def detect_cpu_count() -> int:
    try:
        return os.cpu_count() or 1
    except Exception:
        return 1


def parse_nvidia_smi(output: str) -> List[Dict]:
    """Parses `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`.

    Each line is `<name>, <total MiB>`. Lines that do not match are skipped rather
    than guessed at, so a malformed probe yields fewer devices, never wrong ones.
    """
    devices: List[Dict] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        name, sep, mem = line.rpartition(",")
        if not sep:
            continue
        try:
            vram_mb = int(float(mem.strip()))
        except ValueError:
            continue
        devices.append({"name": name.strip(), "vram_mb": vram_mb})
    return devices


def detect_gpu() -> Optional[List[Dict]]:
    """Returns a list of {name, vram_mb} per GPU, or None when no GPU is visible."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            devices = parse_nvidia_smi(r.stdout)
            if devices:
                return devices
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return [
                {
                    "name": torch.cuda.get_device_name(i),
                    "vram_mb": int(torch.cuda.get_device_properties(i).total_memory // MIB),
                }
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return None


class HardwareProfile:
    def __init__(self, gpu: Optional[List[Dict]] = "probe"):
        self.ram_mb = detect_ram_mb()
        self.cpu_count = detect_cpu_count()
        self.gpu = detect_gpu() if gpu == "probe" else gpu
        self.has_gpu = bool(self.gpu)
        self.vram_mb = max((d["vram_mb"] for d in self.gpu), default=0) if self.gpu else 0
        self.tier = self._tier()

    def _tier(self) -> str:
        if self.has_gpu:
            if self.vram_mb >= HIGH_VRAM_MB:
                return "high"
            if self.vram_mb >= MID_VRAM_MB:
                return "mid"
            return "low"
        if self.ram_mb >= 32000:
            return "high"
        if self.ram_mb >= 8000:
            return "mid"
        return "low"

    def auto_batch(self, device: str = "cpu", max_length: int = 512) -> int:
        """Batch size for the requested device.

        device="cpu": Rust trainer batch, tiered by RAM/VRAM tier (unchanged contract).
        device="gpu": torch micro-batch, tiered by the largest visible card's VRAM and
        scaled down for long sequences. These are conservative starting points, not
        measurements; the GPU pipeline's OOM handler and peak-VRAM log are the real guard.
        """
        if device == "gpu":
            if not self.has_gpu:
                return 1
            if self.vram_mb >= XL_VRAM_MB:
                base = 4
            elif self.vram_mb >= HIGH_VRAM_MB:
                base = 2
            else:
                base = 1
            if max_length > 1024:
                base = max(1, base // 2)
            return base
        return {"high": 128, "mid": 64, "low": 16}[self.tier]

    def auto_epochs(self) -> int:
        return {"high": 5, "mid": 3, "low": 1}[self.tier]

    def auto_start_stacks(self) -> int:
        return 0

    def auto_grow_every(self) -> int:
        return {"high": 200, "mid": 500, "low": 1000}[self.tier]

    def auto_max_stacks(self) -> int:
        return {"high": 16, "mid": 8, "low": 4}[self.tier]

    def auto_lr(self) -> float:
        return 0.05

    def device(self) -> str:
        return "gpu" if self.has_gpu else "cpu"

    def max_rss_mb(self) -> int:
        return int(self.ram_mb * 0.7) if self.ram_mb > 0 else 0

    def threads(self) -> int:
        return max(1, min(self.cpu_count, 8))

    def to_dict(self) -> dict:
        return {
            "ram_mb": self.ram_mb,
            "cpu_count": self.cpu_count,
            "gpu": self.gpu,
            "has_gpu": self.has_gpu,
            "vram_mb": self.vram_mb,
            "tier": self.tier,
        }


def profile() -> HardwareProfile:
    return HardwareProfile()
