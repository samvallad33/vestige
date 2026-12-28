use super::{
    Command, Context, HashSet, Path, PathBuf, SandwichInstallOptions, TtyColorize, UpdateTempDir,
    append_hook_fragment, backup_settings_before_rewrite, copy_companion_files, download_file,
    download_sandwich_source, env, find_sandwich_source_root, fs, home_dir, install_launchd_job,
    kv, read_settings_for_update, release_asset_for, release_download_url,
    remove_legacy_launchd_job, scrub_vestige_hooks, set_unix_mode, verify_release_checksum,
    write_sanhedrin_env,
};

pub(super) fn install_sandwich_from_source(
    source_root: &Path,
    options: &SandwichInstallOptions,
) -> anyhow::Result<()> {
    let home = home_dir()?;
    let claude_dir = home.join(".claude");
    let hooks_dir = claude_dir.join("hooks");
    let agents_dir = claude_dir.join("agents");
    let settings_path = claude_dir.join("settings.json");
    let source_root =
        find_sandwich_source_root(source_root).unwrap_or_else(|| source_root.to_path_buf());
    anyhow::ensure!(
        source_root.join("hooks").is_dir() && source_root.join("agents").is_dir(),
        "Cognitive Sandwich source missing hooks/ or agents/: {}",
        source_root.display()
    );

    let enable_preflight = options.enable_preflight || options.enable_sandwich;
    let mut enable_sanhedrin =
        options.enable_sanhedrin || options.enable_sandwich || options.with_launchd;
    let mut with_launchd = options.with_launchd;
    if with_launchd && (env::consts::OS != "macos" || env::consts::ARCH != "aarch64") {
        println!(
            "{}",
            "--with-launchd is Apple Silicon only; using endpoint-backed Sanhedrin instead."
                .yellow()
        );
        with_launchd = false;
        enable_sanhedrin = true;
    }

    let mut settings = read_settings_for_update(&settings_path)?;
    fs::create_dir_all(&claude_dir)?;
    let (hc, hs) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["sh", "py"],
        0o755,
        options,
    )?;
    let (jc, js) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["json"],
        0o644,
        options,
    )?;
    let (ac, a_s) = copy_companion_files(
        &source_root.join("agents"),
        &agents_dir,
        &["md"],
        0o644,
        options,
    )?;
    kv(
        "Hooks",
        format!("{} installed, {} skipped", hc + jc, hs + js),
    );
    kv("Agents", format!("{ac} installed, {a_s} skipped"));

    if !with_launchd {
        remove_legacy_launchd_job(&home);
    }

    let dashboard_port = env::var("VESTIGE_DASHBOARD_PORT").unwrap_or_else(|_| "3927".to_string());
    let mut endpoint = options
        .sanhedrin_endpoint
        .clone()
        .or_else(|| env::var("VESTIGE_SANHEDRIN_ENDPOINT").ok())
        .or_else(|| env::var("MLX_ENDPOINT").ok())
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    let mut model = options
        .sanhedrin_model
        .clone()
        .or_else(|| env::var("VESTIGE_SANHEDRIN_MODEL").ok())
        .or_else(|| env::var("VESTIGE_SANDWICH_MODEL").ok())
        .unwrap_or_default();
    if with_launchd {
        if endpoint.is_empty() {
            endpoint = "http://127.0.0.1:8080/v1/chat/completions".to_string();
        }
        if model.is_empty() {
            model = "mlx-community/Qwen3.6-35B-A3B-4bit".to_string();
        }
    }
    if enable_sanhedrin {
        if endpoint.is_empty() || model.is_empty() {
            println!(
                "{}",
                "Sanhedrin enabled without a verifier model; it will fail open until VESTIGE_SANHEDRIN_ENDPOINT and VESTIGE_SANHEDRIN_MODEL are set.".yellow()
            );
        }
        write_sanhedrin_env(&hooks_dir, &endpoint, &model, &dashboard_port)?;
    }
    if with_launchd {
        install_launchd_job(&source_root, &home, &model)?;
    }

    backup_settings_before_rewrite(&claude_dir, &settings_path)?;
    scrub_vestige_hooks(&mut settings);
    if enable_preflight {
        append_hook_fragment(
            &mut settings,
            &source_root.join("hooks/settings.preflight.fragment.json"),
        )?;
    }
    if enable_sanhedrin {
        append_hook_fragment(
            &mut settings,
            &source_root.join("hooks/settings.sanhedrin.fragment.json"),
        )?;
    }
    if options.enable_capsule {
        let fragment = vestige_mcp::capsule::load_fragment(
            &source_root.join("hooks/settings.capsule.fragment.json"),
        )
        .map_err(|err| anyhow::anyhow!(err))?;
        vestige_mcp::capsule::append_fragment(&mut settings, &fragment);
    }

    let mut rendered = serde_json::to_vec_pretty(&settings)?;
    rendered.push(b'\n');
    fs::write(&settings_path, rendered)
        .with_context(|| format!("failed to write {}", settings_path.display()))?;

    if enable_preflight || enable_sanhedrin {
        let mut layers = Vec::new();
        if enable_preflight {
            layers.push("preflight");
        }
        if enable_sanhedrin {
            layers.push("sanhedrin");
        }
        kv(
            "Settings",
            format!("enabled optional layer(s): {}", layers.join(", ")),
        );
    } else {
        kv(
            "Settings",
            "no Vestige Claude Code hooks enabled by default",
        );
    }
    Ok(())
}

pub(super) fn run_sandwich_install(
    version: Option<&str>,
    options: &SandwichInstallOptions,
) -> anyhow::Result<()> {
    println!(
        "{}\n",
        "=== Vestige Cognitive Sandwich Install ===".cyan().bold()
    );
    if let Some(source_root) = &options.src {
        install_sandwich_from_source(source_root, options)?;
    } else {
        let temp_dir = UpdateTempDir::create()?;
        let source_root = download_sandwich_source(version, &temp_dir.path)?;
        install_sandwich_from_source(&source_root, options)?;
    }
    println!();
    let any_enabled = options.enable_preflight
        || options.enable_sandwich
        || options.enable_sanhedrin
        || options.with_launchd
        || options.enable_capsule;
    let msg = if any_enabled {
        "Cognitive Sandwich files updated. Restart Claude Code to use enabled optional hooks."
    } else {
        "Cognitive Sandwich files updated. No hooks enabled; no automatic model calls."
    };
    println!("{}", msg.green().bold());
    Ok(())
}

pub(super) fn run_command(command: &mut Command, action: &str) -> anyhow::Result<()> {
    let status = command
        .status()
        .with_context(|| format!("failed to start {action}"))?;
    anyhow::ensure!(status.success(), "{action} failed with status {status}");
    Ok(())
}

pub(super) fn create_private_file(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        fs::File::create(path)
    }
}

pub(super) fn command_output(command: &mut Command, action: &str) -> anyhow::Result<String> {
    let output = command
        .output()
        .with_context(|| format!("failed to start {action}"))?;
    anyhow::ensure!(
        output.status.success(),
        "{action} failed with status {}",
        output.status
    );
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

pub(super) fn powershell_quote(value: &Path) -> String {
    format!("'{}'", value.display().to_string().replace('\'', "''"))
}

pub(super) fn normalize_archive_entry(entry: &str) -> anyhow::Result<String> {
    let normalized = entry.trim().replace('\\', "/");
    let normalized = normalized.strip_prefix("./").unwrap_or(&normalized);
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized.get(1..2) == Some(":")
        || normalized
            .split('/')
            .any(|part| part.is_empty() || part == "..")
    {
        anyhow::bail!("archive contains unsafe entry: {entry}");
    }
    Ok(normalized.to_string())
}

pub(super) fn archive_listing(archive_path: &Path, archive_ext: &str) -> anyhow::Result<String> {
    match archive_ext {
        "tar.gz" => command_output(
            Command::new("tar").arg("-tzf").arg(archive_path),
            "listing Vestige archive with tar",
        ),
        "zip" => command_output(
            Command::new("powershell").args(["-NoProfile", "-Command"]).arg(format!(
                "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                 $zip = [System.IO.Compression.ZipFile]::OpenRead({}); \
                 try {{ $zip.Entries | ForEach-Object {{ $_.FullName }} }} finally {{ $zip.Dispose() }}",
                powershell_quote(archive_path)
            )),
            "listing Vestige archive with PowerShell",
        ),
        other => anyhow::bail!("unsupported release archive extension: {other}"),
    }
}

pub(super) fn extract_archive(
    archive_path: &Path,
    output_dir: &Path,
    archive_ext: &str,
    expected_members: &[String],
) -> anyhow::Result<()> {
    let listing = archive_listing(archive_path, archive_ext)?;
    let expected: HashSet<&str> = expected_members.iter().map(String::as_str).collect();
    for entry in listing.lines().filter(|line| !line.trim().is_empty()) {
        let normalized = normalize_archive_entry(entry)?;
        anyhow::ensure!(
            expected.contains(normalized.as_str()),
            "release archive contains unexpected entry: {entry}"
        );
    }
    match archive_ext {
        "tar.gz" => run_command(
            Command::new("tar")
                .arg("-xzf")
                .arg(archive_path)
                .arg("-C")
                .arg(output_dir),
            "extracting Vestige release archive with tar",
        ),
        "zip" => run_command(
            Command::new("powershell")
                .args(["-NoProfile", "-Command"])
                .arg(format!(
                    "Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
                    powershell_quote(archive_path),
                    powershell_quote(output_dir)
                )),
            "extracting Vestige release archive with PowerShell",
        ),
        other => anyhow::bail!("unsupported release archive extension: {other}"),
    }
}

pub(super) fn replace_binary(source: &Path, destination: &Path) -> anyhow::Result<()> {
    let file_name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid destination path {}", destination.display()))?;
    let temp_destination = destination.with_file_name(format!(
        ".{file_name}.vestige-update-{}",
        std::process::id()
    ));
    fs::copy(source, &temp_destination).with_context(|| {
        format!(
            "failed to stage {} for install at {}",
            source.display(),
            temp_destination.display()
        )
    })?;
    set_unix_mode(&temp_destination, 0o755)?;

    #[cfg(windows)]
    if destination.exists() {
        let backup = destination.with_extension("exe.old");
        let _ = fs::remove_file(&backup);
        if fs::rename(destination, &backup).is_err() {
            fs::remove_file(destination).with_context(|| {
                format!(
                    "failed to replace {}. Close running Vestige processes and retry",
                    destination.display()
                )
            })?;
        }
    }

    fs::rename(&temp_destination, destination).with_context(|| {
        let _ = fs::remove_file(&temp_destination);
        format!(
            "failed to install {}. If this is a system directory, retry with: sudo vestige update",
            destination.display()
        )
    })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_update(
    version: Option<String>,
    install_dir: Option<PathBuf>,
    dry_run: bool,
    no_sandwich: bool,
    sandwich_companion: bool,
    sandwich: SandwichInstallOptions,
) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Update ===".cyan().bold());
    let asset = release_asset_for(env::consts::OS, env::consts::ARCH)?;
    let current_exe = env::current_exe().context("failed to locate current vestige executable")?;
    let install_dir = match install_dir {
        Some(path) => path,
        None => current_exe
            .parent()
            .ok_or_else(|| anyhow::anyhow!("current executable has no parent directory"))?
            .to_path_buf(),
    };
    let url = release_download_url(asset, version.as_deref());
    let archive_name = format!("vestige-mcp-{}.{}", asset.target, asset.archive_ext);

    kv("Current version", env!("CARGO_PKG_VERSION"));
    kv("Release", version.as_deref().unwrap_or("latest"));
    kv("Target", asset.target);
    kv("Install dir", install_dir.display());
    kv("Download", &url);
    if dry_run {
        println!("\n{}", "Dry run: no files changed.".yellow().bold());
        return Ok(());
    }

    fs::create_dir_all(&install_dir).with_context(|| {
        format!(
            "failed to create install directory {}",
            install_dir.display()
        )
    })?;
    let temp_dir = UpdateTempDir::create()?;
    let archive_path = temp_dir.path.join(&archive_name);
    let checksum_path = temp_dir.path.join(format!("{archive_name}.sha256"));

    println!("\n{}", "Downloading release archive...".cyan());
    download_file(&url, &archive_path, "downloading Vestige release archive")?;
    download_file(
        &format!("{url}.sha256"),
        &checksum_path,
        "downloading Vestige release checksum",
    )?;
    verify_release_checksum(&archive_path, &checksum_path)?;

    let binaries = [
        "vestige",
        "vestige-mcp",
        "vestige-hook",
        "vestige-restore",
        "vestige-upgrade",
    ];
    let expected_members: Vec<String> = binaries
        .iter()
        .map(|b| format!("{b}{}", asset.binary_suffix))
        .collect();

    println!("{}", "Extracting release archive...".cyan());
    extract_archive(
        &archive_path,
        &temp_dir.path,
        asset.archive_ext,
        &expected_members,
    )?;
    for filename in &expected_members {
        let source = temp_dir.path.join(filename);
        anyhow::ensure!(
            source.exists(),
            "release archive is missing expected binary: {filename}"
        );
        let destination = install_dir.join(filename);
        println!("  {} {}", "install".dimmed(), destination.display());
        replace_binary(&source, &destination)?;
    }

    println!();
    let installed_mcp = install_dir.join(format!("vestige-mcp{}", asset.binary_suffix));
    if let Ok(output) = Command::new(&installed_mcp).arg("--version").output()
        && output.status.success()
    {
        let ver = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !ver.is_empty() {
            kv("Installed", ver.green());
        }
    }
    println!(
        "{}",
        "Binary update complete. Restart your MCP client to pick up the new binary."
            .green()
            .bold()
    );

    if sandwich_companion && !no_sandwich {
        println!(
            "\n{}",
            "Updating Cognitive Sandwich companion files...".cyan()
        );
        run_sandwich_install(version.as_deref(), &sandwich)?;
    } else if no_sandwich {
        println!(
            "{}",
            "Skipped Cognitive Sandwich companion update (--no-sandwich).".yellow()
        );
    } else {
        println!(
            "{}",
            "Skipped Cognitive Sandwich companion update (default). Pass --sandwich-companion to refresh Claude Code companion files.".yellow()
        );
    }
    Ok(())
}
