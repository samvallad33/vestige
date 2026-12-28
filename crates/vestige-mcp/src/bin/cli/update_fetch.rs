use super::{
    Command, Context, Path, PathBuf, SandwichInstallOptions, Utc, Value, archive_listing, env, fs,
    json, kv, normalize_archive_entry, run_command, set_unix_mode,
};

#[derive(Debug, Clone, Copy)]
pub(super) struct ReleaseAsset {
    pub(super) target: &'static str,
    pub(super) archive_ext: &'static str,
    pub(super) binary_suffix: &'static str,
}

pub(super) struct UpdateTempDir {
    pub(super) path: PathBuf,
}

impl UpdateTempDir {
    pub(super) fn create() -> anyhow::Result<Self> {
        let path = env::temp_dir().join(format!(
            "vestige-update-{}-{}",
            std::process::id(),
            Utc::now().timestamp_millis()
        ));
        fs::create_dir_all(&path)
            .with_context(|| format!("failed to create temp directory {}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for UpdateTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn release_asset_for(os: &str, arch: &str) -> anyhow::Result<ReleaseAsset> {
    let (target, archive_ext, binary_suffix) = match (os, arch) {
        ("macos", "aarch64") => ("aarch64-apple-darwin", "tar.gz", ""),
        ("macos", "x86_64") => ("x86_64-apple-darwin", "tar.gz", ""),
        ("linux", "x86_64") => ("x86_64-unknown-linux-gnu", "tar.gz", ""),
        ("linux", "aarch64") => ("aarch64-unknown-linux-gnu", "tar.gz", ""),
        ("windows", "x86_64") => ("x86_64-pc-windows-msvc", "zip", ".exe"),
        _ => anyhow::bail!(
            "unsupported platform for vestige update: {os}-{arch}. Download manually from https://github.com/samvallad33/vestige/releases"
        ),
    };
    Ok(ReleaseAsset {
        target,
        archive_ext,
        binary_suffix,
    })
}

pub(super) fn normalize_release_tag(version: &str) -> String {
    if version.starts_with('v') {
        version.to_string()
    } else {
        format!("v{version}")
    }
}

pub(super) fn release_download_url(asset: ReleaseAsset, version: Option<&str>) -> String {
    let archive_name = format!("vestige-mcp-{}.{}", asset.target, asset.archive_ext);
    match version {
        Some(v) => format!(
            "https://github.com/samvallad33/vestige/releases/download/{}/{archive_name}",
            normalize_release_tag(v)
        ),
        None => format!(
            "https://github.com/samvallad33/vestige/releases/latest/download/{archive_name}"
        ),
    }
}

pub(super) fn download_file(url: &str, output: &Path, action: &str) -> anyhow::Result<()> {
    run_command(
        Command::new("curl")
            .args(["-fsSL", "-A", "vestige-cli", url, "-o"])
            .arg(output),
        action,
    )
}

pub(super) fn verify_release_checksum(
    archive_path: &Path,
    checksum_path: &Path,
) -> anyhow::Result<()> {
    let raw = fs::read_to_string(checksum_path).with_context(|| {
        format!(
            "failed to read release checksum file {}",
            checksum_path.display()
        )
    })?;
    let expected = raw
        .split_whitespace()
        .next()
        .ok_or_else(|| anyhow::anyhow!("checksum file is empty"))?
        .to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|ch| ch.is_ascii_hexdigit()) {
        anyhow::bail!("checksum file does not contain a valid SHA-256 hash");
    }
    let bytes = fs::read(archive_path)
        .with_context(|| format!("failed to read {}", archive_path.display()))?;
    if vestige_mcp::walk_verify::json::sha256_hex(&bytes) != expected {
        anyhow::bail!(
            "release archive checksum mismatch for {}",
            archive_path.display()
        );
    }
    Ok(())
}

pub(super) fn latest_release_tag() -> anyhow::Result<String> {
    let temp_dir = UpdateTempDir::create()?;
    let metadata_path = temp_dir.path.join("latest-release.json");
    download_file(
        "https://api.github.com/repos/samvallad33/vestige/releases/latest",
        &metadata_path,
        "checking latest Vestige release",
    )?;
    let metadata: Value = serde_json::from_reader(fs::File::open(&metadata_path)?)
        .context("failed to parse latest Vestige release metadata")?;
    metadata
        .get("tag_name")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("latest Vestige release metadata did not include tag_name"))
}

pub(super) fn find_sandwich_source_root(root: &Path) -> Option<PathBuf> {
    if root.join("hooks").is_dir() && root.join("agents").is_dir() {
        return Some(root.to_path_buf());
    }
    fs::read_dir(root).ok()?.flatten().find_map(|entry| {
        let p = entry.path();
        (p.is_dir() && p.join("hooks").is_dir() && p.join("agents").is_dir()).then_some(p)
    })
}

pub(super) fn download_sandwich_source(
    version: Option<&str>,
    output_dir: &Path,
) -> anyhow::Result<PathBuf> {
    let tag = match version {
        Some(v) => normalize_release_tag(v),
        None => latest_release_tag()?,
    };
    let archive_path = output_dir.join(format!("vestige-source-{tag}.tar.gz"));
    let url = format!("https://github.com/samvallad33/vestige/archive/refs/tags/{tag}.tar.gz");
    kv("Sandwich source", &tag);
    download_file(&url, &archive_path, "downloading Vestige source archive")?;
    for entry in archive_listing(&archive_path, "tar.gz")?
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        normalize_archive_entry(entry)?;
    }
    run_command(
        Command::new("tar")
            .arg("-xzf")
            .arg(&archive_path)
            .arg("-C")
            .arg(output_dir),
        "extracting Vestige source archive with tar",
    )?;
    find_sandwich_source_root(output_dir).ok_or_else(|| {
        anyhow::anyhow!("Vestige source archive did not contain hooks/ and agents/ directories")
    })
}

pub(super) fn home_dir() -> anyhow::Result<PathBuf> {
    if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home));
    }
    directories::BaseDirs::new()
        .map(|dirs| dirs.home_dir().to_path_buf())
        .ok_or_else(|| anyhow::anyhow!("failed to locate home directory"))
}

pub(super) fn is_scrubbed_hook_command(command: &str) -> bool {
    const NEEDLES: &[&str] = &[
        "synthesis-preflight.sh",
        "cwd-state-injector.sh",
        "vestige-pulse-daemon.sh",
        "preflight-swarm.sh",
        "load-all-memory.sh",
        "veto-detector.sh",
        "sanhedrin.sh",
        "synthesis-stop-validator.sh",
        "synthesis-gate.sh",
    ];
    NEEDLES.iter().any(|needle| command.contains(needle))
        || vestige_mcp::capsule::is_capsule_command(command)
}

pub(super) fn scrub_vestige_hooks(settings: &mut Value) {
    let Some(hooks) = settings.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    for event_name in [
        "UserPromptSubmit",
        "Stop",
        "SessionStart",
        "PreCompact",
        "PostCompact",
    ] {
        let Some(groups) = hooks.get_mut(event_name).and_then(Value::as_array_mut) else {
            continue;
        };
        for group in groups.iter_mut() {
            if let Some(commands) = group.get_mut("hooks").and_then(Value::as_array_mut) {
                commands.retain(|hook| {
                    !hook
                        .get("command")
                        .and_then(Value::as_str)
                        .is_some_and(is_scrubbed_hook_command)
                });
            }
        }
        groups.retain(|g| {
            g.get("hooks")
                .and_then(Value::as_array)
                .is_some_and(|h| !h.is_empty())
        });
    }
    hooks.retain(|_, v| match v {
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
        Value::Null => false,
        _ => true,
    });
    if hooks.is_empty()
        && let Some(root) = settings.as_object_mut()
    {
        root.remove("hooks");
    }
}

pub(super) fn merge_json(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(base_map), Value::Object(overlay_map)) => {
            for (key, value) in overlay_map {
                match base_map.get_mut(&key) {
                    Some(existing) => merge_json(existing, value),
                    None => {
                        base_map.insert(key, value);
                    }
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

pub(super) fn append_hook_fragment(
    settings: &mut Value,
    fragment_path: &Path,
) -> anyhow::Result<()> {
    let file = fs::File::open(fragment_path)
        .with_context(|| format!("failed to open {}", fragment_path.display()))?;
    let mut fragment: Value = serde_json::from_reader(file)
        .with_context(|| format!("failed to parse {}", fragment_path.display()))?;
    if let Some(Value::Object(frag_hooks)) =
        fragment.as_object_mut().and_then(|r| r.remove("hooks"))
    {
        if !settings.is_object() {
            *settings = json!({});
        }
        let Some(settings_root) = settings.as_object_mut() else {
            anyhow::bail!("settings root must be a JSON object");
        };
        let hooks_val = settings_root.entry("hooks").or_insert_with(|| json!({}));
        if !hooks_val.is_object() {
            *hooks_val = json!({});
        }
        let Some(hooks_obj) = hooks_val.as_object_mut() else {
            anyhow::bail!("hooks must be a JSON object");
        };
        for (event_name, incoming) in frag_hooks {
            if let Value::Array(groups) = incoming {
                let target = hooks_obj.entry(event_name).or_insert_with(|| json!([]));
                if !target.is_array() {
                    *target = json!([]);
                }
                if let Some(arr) = target.as_array_mut() {
                    for group in groups {
                        if !arr.contains(&group) {
                            arr.push(group);
                        }
                    }
                }
            }
        }
    }
    merge_json(settings, fragment);
    Ok(())
}

pub(super) fn copy_companion_files(
    source_dir: &Path,
    destination_dir: &Path,
    allowed_extensions: &[&str],
    mode: u32,
    options: &SandwichInstallOptions,
) -> anyhow::Result<(usize, usize)> {
    fs::create_dir_all(destination_dir)?;
    let (mut copied, mut skipped) = (0, 0);
    for entry in fs::read_dir(source_dir)
        .with_context(|| format!("failed to read {}", source_dir.display()))?
    {
        let source = entry?.path();
        if !source.is_file() {
            continue;
        }
        let ext = source.extension().and_then(|e| e.to_str()).unwrap_or("");
        let Some(file_name) = source.file_name() else {
            continue;
        };
        if !allowed_extensions.contains(&ext)
            || (file_name.to_string_lossy() == "load-all-memory.sh"
                && !options.include_memory_loader)
        {
            continue;
        }
        let destination = destination_dir.join(file_name);
        if destination.exists() && !options.force {
            skipped += 1;
            continue;
        }
        fs::copy(&source, &destination).with_context(|| {
            format!(
                "failed to copy {} to {}",
                source.display(),
                destination.display()
            )
        })?;
        set_unix_mode(&destination, mode)?;
        copied += 1;
    }
    Ok((copied, skipped))
}

pub(super) fn write_sanhedrin_env(
    hooks_dir: &Path,
    endpoint: &str,
    model: &str,
    dashboard_port: &str,
) -> anyhow::Result<()> {
    let q = |v: &str| format!("'{}'", v.replace('\'', "'\\''"));
    let env_path = hooks_dir.join("vestige-sanhedrin.env");
    fs::write(
        &env_path,
        format!(
            "VESTIGE_SANHEDRIN_ENABLED=1\nVESTIGE_SANHEDRIN_ENDPOINT={}\nVESTIGE_SANHEDRIN_MODEL={}\nVESTIGE_DASHBOARD_PORT={}\nVESTIGE_SANHEDRIN_CLAIM_MODE=1\nVESTIGE_SANHEDRIN_OUTPUT=json\n",
            q(endpoint),
            q(model),
            q(dashboard_port)
        ),
    )?;
    set_unix_mode(&env_path, 0o600)?;
    kv("Sanhedrin env", env_path.display());
    Ok(())
}

pub(super) fn install_launchd_job(
    source_root: &Path,
    home: &Path,
    model: &str,
) -> anyhow::Result<()> {
    let launchd_dir = home.join("Library").join("LaunchAgents");
    fs::create_dir_all(&launchd_dir)?;
    let template_path = source_root
        .join("launchd")
        .join("com.vestige.mlx-server.plist.template");
    let template = fs::read_to_string(&template_path)
        .with_context(|| format!("failed to read {}", template_path.display()))?;
    let xml_escape = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace('\'', "&apos;")
    };
    let rendered = template
        .replace("__HOME__", &xml_escape(&home.display().to_string()))
        .replace("__MODEL__", &xml_escape(model));
    let plist = launchd_dir.join("com.vestige.mlx-server.plist");
    fs::write(&plist, rendered)?;
    let _ = Command::new("launchctl").arg("unload").arg(&plist).status();
    run_command(
        Command::new("launchctl").arg("load").arg(&plist),
        "loading Vestige MLX launchd job",
    )?;
    kv("launchd", plist.display());
    Ok(())
}

pub(super) fn remove_legacy_launchd_job(home: &Path) {
    if env::consts::OS != "macos" {
        return;
    }
    let plist = home.join("Library/LaunchAgents/com.vestige.mlx-server.plist");
    if plist.exists() {
        let _ = Command::new("launchctl").arg("unload").arg(&plist).status();
        if fs::remove_file(&plist).is_ok() {
            kv("launchd", "removed old Sanhedrin launchd job");
        }
    }
}

pub(super) fn read_settings_for_update(settings_path: &Path) -> anyhow::Result<Value> {
    let raw = match fs::read_to_string(settings_path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(json!({})),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to read {}", settings_path.display()));
        }
    };
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    let settings: Value = serde_json::from_str(&raw).with_context(|| {
        format!(
            "{} is not valid JSON; fix or move it and re-run (it was left unchanged)",
            settings_path.display()
        )
    })?;
    anyhow::ensure!(
        settings.is_object(),
        "{} does not hold a JSON object; fix or move it and re-run (it was left unchanged)",
        settings_path.display()
    );
    Ok(settings)
}

pub(super) fn backup_settings_before_rewrite(
    claude_dir: &Path,
    settings_path: &Path,
) -> anyhow::Result<()> {
    if !settings_path.exists() {
        return Ok(());
    }
    let first = claude_dir.join("settings.json.bak.pre-sandwich");
    let mut targets = vec![claude_dir.join("settings.json.bak.last-sandwich")];
    if !first.exists() {
        targets.push(first);
    }
    for target in targets {
        fs::copy(settings_path, &target)
            .with_context(|| format!("failed to back up to {}", target.display()))?;
        set_unix_mode(&target, 0o600)?;
    }
    Ok(())
}
