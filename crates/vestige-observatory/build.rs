//! Compile all `.slang` shaders under `shaders/` to `.wgsl` via `slangc -target wgsl`
//! into `$OUT_DIR/*.wgsl` so `wgpu::ShaderSource::Wgsl` loads 100% Slang-authored shaders.

#![allow(clippy::print_stdout, reason = "cargo build script directives")]

use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENTRY_SHADERS: &[&str] = &[
    "environment_sky",
    "sim_gray_scott",
    "sim_physarum_decay",
    "sim_physarum_agents",
    "physarum_flow",
    "guard_kerr",
    "field_ferrofluid",
    "strata_chladni",
    "causal_edges",
    "ledger_helix",
    "pty_quad",
    "persistence",
    "bloom_downsample",
    "bloom_upsample",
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
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);

    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("common.slang").display()
    );

    let slangc = find_slangc();

    for name in ENTRY_SHADERS {
        let src = shader_dir.join(format!("{name}.slang"));
        let dst = out_dir.join(format!("{name}.wgsl"));
        println!("cargo:rerun-if-changed={}", src.display());

        let output = Command::new(&slangc)
            .arg(&src)
            .arg("-I")
            .arg(&shader_dir)
            .arg("-target")
            .arg("wgsl")
            .arg("-o")
            .arg(&dst)
            .output()
            .map_err(|e| format!("failed to invoke slangc for {name}.slang: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("slangc failed for {name}.slang:\n{stderr}").into());
        }
    }
    Ok(())
}
