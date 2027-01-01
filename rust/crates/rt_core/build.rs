//! Compiles custom CUDA kernels (`src/cuda/*.cu`) to PTX when `--features cuda` is enabled.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/fused_ce.cu");
    println!("cargo:rerun-if-changed=src/cuda/fused_rmsnorm.cu");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let compute_cap = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "75".to_string());
    let arch = format!("-arch=sm_{compute_cap}");

    for stem in ["fused_ce", "fused_rmsnorm"] {
        let src = format!("src/cuda/{stem}.cu");
        let ptx = out_dir.join(format!("{stem}.ptx"));
        let status = Command::new("nvcc")
            .args(["-ptx", "-O3", &arch, &src, "-o"])
            .arg(&ptx)
            .status();

        match status {
            Ok(s) if s.success() => {
                println!("cargo:rustc-cfg=has_cuda_{stem}");
            }
            Ok(s) => {
                println!("cargo:warning=nvcc failed for {src} (exit {s}); falling back to candle ops");
            }
            Err(e) => {
                println!("cargo:warning=nvcc unavailable for {src} ({e}); falling back to candle ops");
            }
        }
    }
}
