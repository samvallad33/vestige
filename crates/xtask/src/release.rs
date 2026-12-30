//! Release manifest parity, deterministic archive staging, and npm staging.
//!
//! Pure-Rust replacement for `scripts/prepare-release.py`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Map, Value, json};

use crate::archives::{inspect_tar_gz, inspect_zip, sha256_file, write_tar_gz, write_zip};

pub const TARGETS: &[(&str, Option<&str>)] = &[
    ("aarch64-apple-darwin", Some("darwin-arm64")),
    ("x86_64-apple-darwin", Some("darwin-x64")),
    ("x86_64-unknown-linux-gnu", Some("linux-x64")),
    ("aarch64-unknown-linux-gnu", Some("linux-arm64")),
    ("x86_64-pc-windows-msvc", Some("win32-x64")),
    ("aarch64-linux-android", None),
];

pub const BINARIES: &[&str] = &[
    "vestige-mcp",
    "vestige",
    "vestige-hook",
    "vestige-restore",
    "vestige-upgrade",
];

const STATIC_JSON_MANIFESTS: &[&str] = &[
    "package.json",
    "apps/dashboard/package.json",
    "packages/vestige-mcp-npm/package.json",
    "packages/vestige-mcpb/manifest.json",
    "server.json",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveRecord {
    pub target: String,
    pub archive: String,
    pub sha256: String,
    pub bytes: u64,
}

impl ArchiveRecord {
    pub fn to_json(&self) -> Value {
        json!({
            "target": self.target,
            "archive": self.archive,
            "sha256": self.sha256,
            "bytes": self.bytes,
        })
    }
}

pub fn is_valid_target(target: &str) -> bool {
    TARGETS.iter().any(|(t, _)| *t == target)
}

pub fn expected_files(target: &str) -> Vec<String> {
    let names: &[&str] = if target.ends_with("android") {
        &["vestige-mcp", "vestige-upgrade"]
    } else {
        BINARIES
    };
    names
        .iter()
        .map(|name| {
            if target.ends_with("msvc") {
                format!("{name}.exe")
            } else {
                (*name).to_string()
            }
        })
        .collect()
}

pub fn archive_name(target: &str) -> String {
    let suffix = if target.ends_with("msvc") {
        "zip"
    } else {
        "tar.gz"
    };
    format!("vestige-mcp-{target}.{suffix}")
}

fn is_semver_xyz(version: &str) -> bool {
    let mut parts = version.split('.');
    let Some(a) = parts.next() else { return false };
    let Some(b) = parts.next() else { return false };
    let Some(c) = parts.next() else { return false };
    parts.next().is_none()
        && !a.is_empty()
        && !b.is_empty()
        && !c.is_empty()
        && a.bytes().all(|x| x.is_ascii_digit())
        && b.bytes().all(|x| x.is_ascii_digit())
        && c.bytes().all(|x| x.is_ascii_digit())
}

pub fn check_version(version: &str, root: &Path) -> Result<String, String> {
    if !is_semver_xyz(version) {
        return Err("version must have the form X.Y.Z".to_string());
    }

    let mut json_manifests: Vec<String> = STATIC_JSON_MANIFESTS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for (_, platform) in TARGETS {
        if let Some(p) = platform {
            json_manifests.push(format!("packages/mcp-{p}/package.json"));
        }
    }

    for rel in &json_manifests {
        let raw =
            fs::read_to_string(root.join(rel)).map_err(|e| format!("failed reading {rel}: {e}"))?;
        let pkg: Value =
            serde_json::from_str(&raw).map_err(|e| format!("invalid JSON in {rel}: {e}"))?;
        let found = pkg
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("<missing>");
        if found != version {
            return Err(format!("{rel}: {found} does not match {version}"));
        }
        if let Some(opt_deps) = pkg.get("optionalDependencies").and_then(Value::as_object) {
            for (dep, pinned) in opt_deps {
                if dep.starts_with("@vestige/mcp-") && pinned.as_str() != Some(version) {
                    return Err(format!("{rel}: {dep} must pin {version}"));
                }
            }
        }
        if let Some(packages) = pkg.get("packages").and_then(Value::as_array) {
            for entry in packages {
                if entry.get("registryType").and_then(Value::as_str) == Some("oci") {
                    let ident = entry
                        .get("identifier")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !ident.ends_with(&format!(":{version}")) {
                        return Err(format!("{rel}: OCI registry entry must tag :{version}"));
                    }
                } else if entry.get("version").and_then(Value::as_str) != Some(version) {
                    return Err(format!("{rel}: registry entry must use {version}"));
                }
            }
        }
    }

    let root_cargo = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed reading Cargo.toml: {e}"))?;
    let mut cargo_manifests = vec!["Cargo.toml".to_string()];
    for member in workspace_members(&root_cargo) {
        cargo_manifests.push(format!("{member}/Cargo.toml"));
    }

    for rel in &cargo_manifests {
        let full = root.join(rel);
        if !full.is_file() {
            continue;
        }
        let text = fs::read_to_string(&full).map_err(|e| format!("failed reading {rel}: {e}"))?;
        let inherits_workspace = rel != "Cargo.toml"
            && text.lines().any(|line| {
                let t = line.trim();
                t.starts_with("version.workspace")
                    && t.split_once('=')
                        .is_some_and(|(_, rhs)| rhs.trim() == "true")
            });
        let found = text.lines().find_map(|line| {
            let trimmed = line.trim();
            let rest = trimmed.strip_prefix("version = \"")?;
            rest.strip_suffix('"')
        });
        if !inherits_workspace && found != Some(version) {
            return Err(format!("{rel}: product version does not match {version}"));
        }
    }

    let mcp_cargo = fs::read_to_string(root.join("crates/vestige-mcp/Cargo.toml"))
        .map_err(|e| format!("failed reading crates/vestige-mcp/Cargo.toml: {e}"))?;
    let expected_dep = format!("vestige-core = {{ version = \"{version}\"");
    if !mcp_cargo.contains(&expected_dep) {
        return Err("vestige-mcp must depend on the matching vestige-core version".to_string());
    }

    Ok(format!(
        "Product manifests and npm binary pins match {version}"
    ))
}

fn workspace_members(cargo_toml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_members = false;
    for line in cargo_toml.lines() {
        let t = line.trim();
        if t == "members = [" {
            in_members = true;
            continue;
        }
        if in_members {
            if t == "]" {
                break;
            }
            let cleaned = t.trim_end_matches(',').trim_matches('"');
            if !cleaned.is_empty() && !cleaned.starts_with('#') {
                out.push(cleaned.to_string());
            }
        }
    }
    out
}

pub fn package_archive(target: &str, build_root: &Path, output: &Path) -> Result<Value, String> {
    if !is_valid_target(target) {
        return Err(format!("unknown release target: {target}"));
    }
    let files = expected_files(target);
    let source = build_root.join(target).join("release");
    let mut entry_paths: Vec<(String, PathBuf)> = Vec::with_capacity(files.len());
    for name in &files {
        let path = source.join(name);
        let meta = fs::symlink_metadata(&path).map_err(|_| {
            format!(
                "missing, empty, or symlinked build output: {}",
                path.display()
            )
        })?;
        if !meta.is_file() || meta.file_type().is_symlink() || meta.len() == 0 {
            return Err(format!(
                "missing, empty, or symlinked build output: {}",
                path.display()
            ));
        }
        entry_paths.push((name.clone(), path));
    }

    fs::create_dir_all(output)
        .map_err(|e| format!("failed creating output dir {}: {e}", output.display()))?;
    let name = archive_name(target);
    let archive = output.join(&name);
    let checksum_file = output.join(format!("{name}.sha256"));
    if archive.exists() || checksum_file.exists() {
        return Err(format!(
            "refusing to overwrite staged archive {}",
            archive.display()
        ));
    }

    let borrowed: Vec<(&str, &Path)> = entry_paths
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_path()))
        .collect();
    if Path::new(&name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    {
        write_zip(&archive, &borrowed)?;
    } else {
        write_tar_gz(&archive, &borrowed)?;
    }
    let checksum = sha256_file(&archive)?;
    fs::write(&checksum_file, format!("{checksum}  {name}\n"))
        .map_err(|e| format!("failed writing checksum {}: {e}", checksum_file.display()))?;

    Ok(json!({
        "target": target,
        "archive": archive.display().to_string(),
        "sha256": checksum,
    }))
}

pub fn inspect_archive(
    target: &str,
    assets: &Path,
    destination: Option<&Path>,
) -> Result<ArchiveRecord, String> {
    let name = archive_name(target);
    let archive = assets.join(&name);
    let checksum_file = assets.join(format!("{name}.sha256"));
    let archive_meta = fs::symlink_metadata(&archive)
        .map_err(|e| format!("missing release asset {}: {e}", archive.display()))?;
    let chk_meta = fs::symlink_metadata(&checksum_file)
        .map_err(|e| format!("missing checksum file {}: {e}", checksum_file.display()))?;
    if archive_meta.file_type().is_symlink() || chk_meta.file_type().is_symlink() {
        return Err(format!("symlinked release asset: {}", archive.display()));
    }
    let chk_raw = fs::read_to_string(&checksum_file)
        .map_err(|e| format!("failed reading checksum {}: {e}", checksum_file.display()))?;
    let parts: Vec<&str> = chk_raw.split_whitespace().collect();
    let actual = sha256_file(&archive)?;
    if parts.len() != 2
        || parts.first().copied() != Some(actual.as_str())
        || parts.get(1).copied() != Some(name.as_str())
    {
        return Err(format!(
            "checksum mismatch or malformed checksum for {name}"
        ));
    }

    let required: BTreeSet<String> = expected_files(target).into_iter().collect();
    if Path::new(&name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    {
        inspect_zip(&archive, &required, destination)?;
    } else {
        inspect_tar_gz(&archive, &required, destination)?;
    }

    Ok(ArchiveRecord {
        target: target.to_string(),
        archive: name,
        sha256: actual,
        bytes: archive_meta.len(),
    })
}

pub fn verify_assets(assets: &Path) -> Result<Value, String> {
    let mut records = Vec::with_capacity(TARGETS.len());
    for &(target, _) in TARGETS {
        records.push(inspect_archive(target, assets, None)?.to_json());
    }
    Ok(json!({ "archives": records }))
}

pub fn stage_npm(
    version: &str,
    assets: &Path,
    output: &Path,
    root: &Path,
) -> Result<String, String> {
    check_version(version, root)?;
    let mut verified_records = Vec::with_capacity(TARGETS.len());
    for &(target, _) in TARGETS {
        verified_records.push(inspect_archive(target, assets, None)?);
    }
    if output.exists() {
        return Err(format!(
            "staging directory already exists: {}",
            output.display()
        ));
    }
    fs::create_dir_all(output)
        .map_err(|e| format!("failed creating staging dir {}: {e}", output.display()))?;

    for &(target, platform_opt) in TARGETS {
        let Some(platform) = platform_opt else {
            continue;
        };
        let dest = output.join(format!("mcp-{platform}"));
        let bin_dir = dest.join("bin");
        fs::create_dir_all(&bin_dir)
            .map_err(|e| format!("failed creating {}: {e}", bin_dir.display()))?;
        fs::copy(
            root.join(format!("packages/mcp-{platform}/package.json")),
            dest.join("package.json"),
        )
        .map_err(|e| format!("failed copying package.json for {platform}: {e}"))?;
        inspect_archive(target, assets, Some(&bin_dir))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for entry in fs::read_dir(&bin_dir)
                .map_err(|e| format!("failed reading {}: {e}", bin_dir.display()))?
            {
                let path = entry
                    .map_err(|e| format!("failed reading bin entry: {e}"))?
                    .path();
                fs::set_permissions(&path, fs::Permissions::from_mode(0o755))
                    .map_err(|e| format!("failed chmod {}: {e}", path.display()))?;
            }
        }
    }

    let source_name = "vestige-mcp-npm";
    let source = root.join("packages").join(source_name);
    let dest = output.join(source_name);
    copy_dir_no_symlinks(&source, &dest)?;

    let manifest_path = dest.join("package.json");
    let raw_manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed reading staged manifest: {e}"))?;
    let mut manifest: Value = serde_json::from_str(&raw_manifest)
        .map_err(|e| format!("invalid staged package.json: {e}"))?;
    let mut opt_deps = Map::new();
    for &(_, platform_opt) in TARGETS {
        if let Some(platform) = platform_opt {
            opt_deps.insert(
                format!("@vestige/mcp-{platform}"),
                Value::String(version.to_string()),
            );
        }
    }
    if let Some(obj) = manifest.as_object_mut() {
        obj.insert("optionalDependencies".to_string(), Value::Object(opt_deps));
    }
    let pretty = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("failed serializing staged manifest: {e}"))?;
    fs::write(&manifest_path, format!("{pretty}\n"))
        .map_err(|e| format!("failed writing staged manifest: {e}"))?;

    let source_commit = git_output(root, &["rev-parse", "HEAD"])?;
    let dirty = !git_output(root, &["status", "--porcelain"])?.is_empty();
    let prep = json!({
        "version": version,
        "sourceCommit": source_commit,
        "sourceTreeDirty": dirty,
        "published": false,
        "note": "Local staging only; inspect source dirty state before shipping.",
        "archives": verified_records.iter().map(ArchiveRecord::to_json).collect::<Vec<_>>(),
    });
    let prep_json = serde_json::to_string_pretty(&prep)
        .map_err(|e| format!("failed serializing preparation.json: {e}"))?;
    fs::write(output.join("preparation.json"), format!("{prep_json}\n"))
        .map_err(|e| format!("failed writing preparation.json: {e}"))?;

    Ok(format!(
        "Staged five platform packages and vestige-mcp-server in {}",
        output.display()
    ))
}

fn copy_dir_no_symlinks(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("failed creating {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("failed reading {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("failed reading dir entry: {e}"))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "node_modules" || name_str == "__pycache__" || name_str.ends_with(".tgz") {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("failed stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink in npm package source: {}", path.display()));
        }
        let target = dst.join(&name);
        if meta.is_dir() {
            copy_dir_no_symlinks(&path, &target)?;
        } else {
            fs::copy(&path, &target)
                .map_err(|e| format!("failed copying {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn git_output(root: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .map_err(|e| format!("failed spawning git: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn verify_server_json(
    root: &Path,
    expected_ver: &str,
    expected_name: &str,
) -> Result<String, String> {
    let raw = fs::read_to_string(root.join("server.json"))
        .map_err(|e| format!("failed reading server.json: {e}"))?;
    let server: Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid server.json: {e}"))?;
    let name = server.get("name").and_then(Value::as_str).unwrap_or("");
    if name != expected_name {
        return Err(format!("server.json name '{name}' != '{expected_name}'"));
    }
    let ver = server.get("version").and_then(Value::as_str).unwrap_or("");
    if ver != expected_ver {
        return Err(format!("server.json version '{ver}' != '{expected_ver}'"));
    }
    if let Some(pkgs) = server.get("packages").and_then(Value::as_array) {
        for (idx, pkg) in pkgs.iter().enumerate() {
            let reg = pkg
                .get("registryType")
                .and_then(Value::as_str)
                .unwrap_or("");
            let ident = pkg.get("identifier").and_then(Value::as_str).unwrap_or("");
            if reg == "oci" {
                if !ident.ends_with(&format!(":{expected_ver}")) {
                    return Err(format!(
                        "packages[{idx}] OCI tag '{ident}' must end with :{expected_ver}"
                    ));
                }
            } else if pkg.get("version").and_then(Value::as_str) != Some(expected_ver) {
                return Err(format!(
                    "packages[{idx}] version does not equal {expected_ver}"
                ));
            }
        }
    }
    Ok(format!(
        "Verified server.json version {expected_ver} for {expected_name}"
    ))
}

pub fn cargo_lock_version(root: &Path, crate_name: &str) -> Result<String, String> {
    let raw = fs::read_to_string(root.join("Cargo.lock"))
        .map_err(|e| format!("failed reading Cargo.lock: {e}"))?;
    let target_name = format!("name = \"{crate_name}\"");
    let mut matched = false;
    for line in raw.lines() {
        let t = line.trim();
        if t == "[[package]]" {
            matched = false;
            continue;
        }
        if t == target_name {
            matched = true;
            continue;
        }
        if matched
            && let Some(rest) = t.strip_prefix("version = \"")
            && let Some(ver) = rest.strip_suffix('"')
        {
            return Ok(ver.to_string());
        }
    }
    Err(format!("crate '{crate_name}' not found in Cargo.lock"))
}

pub fn url_encode_component(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len() * 3);
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push('%');
            if let Some(&hi) = HEX.get(usize::from(b >> 4)) {
                out.push(char::from(hi));
            }
            if let Some(&lo) = HEX.get(usize::from(b & 0x0f)) {
                out.push(char::from(lo));
            }
        }
    }
    out
}
