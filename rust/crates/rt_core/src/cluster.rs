//! Automatic multi-GPU detection and hardware-aware training plan (`AutoCluster` / `AutoPlan`).
//! Works dynamically for 0 (CPU), 1, 2, 4, 5, 6, ... N GPUs with zero hardcoded counts.

use crate::Device;
use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub compute_cap: f32,
}

/// Detects available NVIDIA GPUs via `nvidia-smi` (zero extra dependencies).
pub fn detect_gpus() -> Vec<GpuInfo> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();

    let Ok(out) = out else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 5 {
            continue;
        }
        let Ok(index) = parts[0].parse::<usize>() else {
            continue;
        };
        let name = parts[1].to_string();
        let total_vram_mb = parts[2].parse::<u64>().unwrap_or(0);
        let free_vram_mb = parts[3].parse::<u64>().unwrap_or(0);
        let compute_cap = parts[4].parse::<f32>().unwrap_or(7.5);
        gpus.push(GpuInfo {
            index,
            name,
            total_vram_mb,
            free_vram_mb,
            compute_cap,
        });
    }
    gpus
}

/// Detects Apple Silicon Metal GPU on macOS (zero extra dependencies).
pub fn detect_metal_gpus() -> Vec<GpuInfo> {
    if !cfg!(target_os = "macos") {
        return Vec::new();
    }
    let arch_out = Command::new("uname").arg("-m").output();
    let is_arm = arch_out
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "arm64")
        .unwrap_or(false);
    if !is_arm {
        return Vec::new();
    }
    let name = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple Silicon Metal".to_string());
    let mem_bytes = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .unwrap_or(0);
    let total_vram_mb = mem_bytes / (1024 * 1024);
    // Reserve ~25% of unified memory for macOS.
    let free_vram_mb = (total_vram_mb * 3) / 4;
    vec![GpuInfo {
        index: 0,
        name,
        total_vram_mb,
        free_vram_mb,
        compute_cap: 0.0,
    }]
}

/// Detects available AMD ROCm GPUs via `rocm-smi` (zero extra dependencies).
pub fn detect_rocm_gpus() -> Vec<GpuInfo> {
    let out = Command::new("rocm-smi")
        .args(["--showproductname", "--csv"])
        .output();
    let Ok(out) = out else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for (idx, line) in text.lines().skip(1).enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let name = trimmed
            .split(',')
            .last()
            .unwrap_or("AMD ROCm GPU")
            .trim()
            .to_string();
        gpus.push(GpuInfo {
            index: idx,
            name,
            total_vram_mb: 0,
            free_vram_mb: 0,
            compute_cap: 0.0,
        });
    }
    gpus
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AutoPlan {
    pub world_size: usize,
    pub devices: Vec<String>,
    pub dtype: String,
    pub seq_len: usize,
    pub micro_batch_size: usize,
    pub grad_accum: usize,
    pub min_free_vram_mb: u64,
}

impl AutoPlan {
    /// Computes an optimal, zero-hardcoded training plan for whatever hardware is present:
    /// NVIDIA CUDA -> Apple Silicon Metal -> AMD ROCm (CPU fallback in candle) -> CPU.
    pub fn compute(seq_len: usize, target_tokens_per_step: usize) -> Self {
        let gpus = detect_gpus();
        if gpus.is_empty() {
            let metal_gpus = detect_metal_gpus();
            if !metal_gpus.is_empty() {
                let free_mb = metal_gpus[0].free_vram_mb;
                let micro_batch_size = if free_mb >= 24_000 { 4 } else if free_mb >= 12_000 { 2 } else { 1 };
                let tokens_per_micro = (micro_batch_size * seq_len).max(1);
                let grad_accum = (target_tokens_per_step + tokens_per_micro - 1) / tokens_per_micro;
                return Self {
                    world_size: 1,
                    devices: vec!["metal".to_string()],
                    dtype: "f16".to_string(),
                    seq_len,
                    micro_batch_size,
                    grad_accum: grad_accum.max(1),
                    min_free_vram_mb: free_mb,
                };
            }
            return Self {
                world_size: 1,
                devices: vec!["cpu".to_string()],
                dtype: "f32".to_string(),
                seq_len,
                micro_batch_size: 1,
                grad_accum: (target_tokens_per_step / seq_len.max(1)).max(1),
                min_free_vram_mb: 0,
            };
        }

        let world_size = gpus.len();
        let min_free_vram_mb = gpus.iter().map(|g| g.free_vram_mb).min().unwrap_or(0);
        let min_cc = gpus
            .iter()
            .map(|g| g.compute_cap)
            .fold(f32::INFINITY, f32::min);

        // Ampere+ (SM >= 8.0) supports BF16 natively; T4 (SM 7.5) uses FP16 + GradScaler.
        let dtype = if min_cc >= 8.0 { "bf16" } else { "f16" }.to_string();

        // Conservative VRAM heuristic for LoRA micro-batch sizing.
        let micro_batch_size = if min_free_vram_mb >= 40_000 {
            8
        } else if min_free_vram_mb >= 20_000 {
            4
        } else if min_free_vram_mb >= 10_000 {
            2
        } else {
            1
        };

        let tokens_per_micro = (micro_batch_size * seq_len * world_size).max(1);
        let grad_accum = (target_tokens_per_step + tokens_per_micro - 1) / tokens_per_micro;
        let devices = gpus.iter().map(|g| format!("cuda:{}", g.index)).collect();

        Self {
            world_size,
            devices,
            dtype,
            seq_len,
            micro_batch_size,
            grad_accum: grad_accum.max(1),
            min_free_vram_mb,
        }
    }

    pub fn primary_device(&self) -> Device {
        Device::parse(&self.devices[0]).unwrap_or(Device::Cpu)
    }
}
