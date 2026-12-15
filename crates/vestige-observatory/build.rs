//! Compile the bespoke data-bound `.slang` shaders under `shaders/` to `.wgsl`
//! via `slangc -target wgsl` into `$OUT_DIR/*.wgsl` so `wgpu::ShaderSource::Wgsl`
//! loads 100% Slang-authored shaders.

#![allow(clippy::print_stdout, reason = "cargo build script directives")]

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENTRY_SHADERS: &[&str] = &[
    "environment_sky",
    "strata_chladni",
    "causal_edges",
    "tonemap",
];

fn find_slangc() -> PathBuf {
    if let Ok(p) = env::var("SLANGC") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(home) = env::var("HOME") {
        let local = Path::new(&home).join(".local/bin/slangc");
        if local.is_file() {
            return local;
        }
    }
    PathBuf::from("slangc")
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let shader_dir = manifest_dir.join("shaders");
    let prebuilt_dir = shader_dir.join("prebuilt");
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);

    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("common.slang").display()
    );

    let slangc = find_slangc();

    for name in ENTRY_SHADERS {
        let src = shader_dir.join(format!("{name}.slang"));
        let prebuilt = prebuilt_dir.join(format!("{name}.wgsl"));
        let dst = out_dir.join(format!("{name}.wgsl"));
        println!("cargo:rerun-if-changed={}", src.display());
        println!("cargo:rerun-if-changed={}", prebuilt.display());

        let slang_ok = Command::new(&slangc)
            .arg(&src)
            .arg("-I")
            .arg(&shader_dir)
            .arg("-target")
            .arg("wgsl")
            .arg("-o")
            .arg(&dst)
            .output()
            .is_ok_and(|out| out.status.success());

        if !slang_ok {
            fs::copy(&prebuilt, &dst).map_err(|e| {
                format!(
                    "slangc unavailable and prebuilt WGSL fallback failed for {}: {e}",
                    prebuilt.display()
                )
            })?;
        }
    }
    Ok(())
}
