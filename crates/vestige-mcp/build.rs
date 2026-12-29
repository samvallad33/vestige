use std::path::{Path, PathBuf};
use std::process::Command;

fn git_stdout(args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn watch_git_head() {
    let git_dir = git_stdout(&["-C", "../..", "rev-parse", "--git-dir"]).map(|raw| {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            Path::new("../..").join(p)
        }
    });
    if let Some(dir) = git_dir {
        let head_path = dir.join("HEAD");
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head) = std::fs::read_to_string(&head_path)
            && let Some(ref_rel) = head.trim().strip_prefix("ref: ").map(str::trim)
            && !ref_rel.is_empty()
        {
            let ref_path = dir.join(ref_rel);
            if ref_path.exists() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
        }
        let packed = dir.join("packed-refs");
        if packed.exists() {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
        if let Some(common_raw) = git_stdout(&["-C", "../..", "rev-parse", "--git-common-dir"]) {
            let common = PathBuf::from(common_raw);
            let common_abs = if common.is_absolute() {
                common
            } else {
                Path::new("../..").join(common)
            };
            if let Ok(head) = std::fs::read_to_string(&head_path)
                && let Some(ref_rel) = head.trim().strip_prefix("ref: ").map(str::trim)
                && !ref_rel.is_empty()
            {
                let common_ref = common_abs.join(ref_rel);
                if common_ref != dir.join(ref_rel) && common_ref.exists() {
                    println!("cargo:rerun-if-changed={}", common_ref.display());
                }
            }
            let common_packed = common_abs.join("packed-refs");
            if common_packed != packed && common_packed.exists() {
                println!("cargo:rerun-if-changed={}", common_packed.display());
            }
        }
    } else {
        println!("cargo:rerun-if-changed=../../.git/HEAD");
    }
}

fn main() {
    watch_git_head();
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // Match the 8 MB default main-thread stack on Linux and macOS in Windows debug builds.
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    }
    let sha = git_stdout(&["-C", "../..", "rev-parse", "--short=8", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=VESTIGE_GIT_SHA={sha}");
}
