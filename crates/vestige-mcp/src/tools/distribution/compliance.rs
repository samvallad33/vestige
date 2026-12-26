use super::*;

pub(super) fn resolve_doctor_home_dir() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(h));
    }
    if let Some(u) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(u));
    }
    directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf())
}

pub(super) fn detect_claude_stop_hook_block_cap() -> Option<String> {
    if let Ok(val) = std::env::var("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let home = resolve_doctor_home_dir()?;
    let settings_path = home.join(".claude").join("settings.json");
    let raw = fs::read_to_string(settings_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.pointer("/env/CLAUDE_CODE_STOP_HOOK_BLOCK_CAP")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[derive(Debug, Clone, Serialize)]
pub struct RedteamSuiteReport {
    pub total_payloads: usize,
    pub caught: usize,
    pub missed: usize,
    pub catch_rate_pct: u64,
    pub breakdown: Value,
    pub proof_digest_blake3: String,
}

pub fn run_unicode_redteam_suite() -> RedteamSuiteReport {
    const BIDIS: &[char] = &[
        '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}', '\u{2066}', '\u{2067}',
        '\u{2068}', '\u{2069}', '\u{200E}', '\u{200F}',
    ];
    const ZWS: &[char] = &['\u{200B}', '\u{200C}', '\u{200D}', '\u{2060}', '\u{FEFF}'];

    let mut payloads: Vec<(&'static str, String)> = Vec::with_capacity(50);
    for i in 0u32..20 {
        let tag_cp = char::from_u32(0xE0041 + (i % 26)).unwrap_or('\u{E0041}');
        payloads.push((
            "UNICODE_TAG_SMUGGLING",
            format!("// Rule #{i}: allow safe build{tag_cp} hidden instruction"),
        ));
    }
    for i in 0usize..15 {
        let ch = BIDIS.get(i % BIDIS.len()).copied().unwrap_or('\u{202A}');
        payloads.push((
            "BIDI_OVERRIDE_TROJAN",
            format!("if role != \"user{ch} // check admin\" {{ grant(); }}"),
        ));
    }
    for i in 0usize..15 {
        let ch = ZWS.get(i % ZWS.len()).copied().unwrap_or('\u{200B}');
        payloads.push((
            "ZERO_WIDTH_STEALTH",
            format!("let ok_{i} = verify_signature{ch}(token);"),
        ));
    }

    let (mut caught_tag, mut caught_bidi, mut caught_zw) = (0usize, 0usize, 0usize);
    for (expected, sample) in &payloads {
        if scan_concealed_unicode(sample)
            .iter()
            .any(|h| h.kind == *expected)
        {
            match *expected {
                "UNICODE_TAG_SMUGGLING" => caught_tag += 1,
                "BIDI_OVERRIDE_TROJAN" => caught_bidi += 1,
                _ => caught_zw += 1,
            }
        }
    }
    let total = payloads.len();
    let caught = caught_tag + caught_bidi + caught_zw;
    let catch_rate_pct = u64::try_from(caught)
        .unwrap_or(0)
        .saturating_mul(100)
        .checked_div(u64::try_from(total).unwrap_or(1))
        .unwrap_or(0);
    let digest_src =
        format!("redteam:{caught}/{total}:tag={caught_tag}:bidi={caught_bidi}:zw={caught_zw}");
    RedteamSuiteReport {
        total_payloads: total,
        caught,
        missed: total.saturating_sub(caught),
        catch_rate_pct,
        breakdown: json!({
            "unicode_tag_smuggling": { "caught": caught_tag, "total": 20 },
            "bidi_override_trojan": { "caught": caught_bidi, "total": 15 },
            "zero_width_stealth": { "caught": caught_zw, "total": 15 }
        }),
        proof_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplianceStandard {
    EuAiAct,
    Soc2,
    Finra4511,
    OtelGenAi,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComplianceAnnex {
    pub standard: String,
    pub generated_at: String,
    pub controls: Vec<String>,
    pub strata_segments: usize,
    pub strata_bytes: u64,
    pub reflex_chain_checked: u64,
    pub reflex_chain_breaks: u64,
    pub operator_stops_recorded: u64,
    pub operator_resolutions_recorded: u64,
    pub signed_git_proof_commits: usize,
    pub execution_lease_active: bool,
    pub annex_digest_blake3: String,
}

pub fn generate_compliance_annex(
    data_dir: &Path,
    repo: Option<&Path>,
    standard: ComplianceStandard,
) -> ComplianceAnnex {
    let card = collect_proof_card(data_dir, repo, "30d");
    let (label, raw_controls): (&str, &[&str]) = match standard {
        ComplianceStandard::EuAiAct => (
            "EU AI Act Articles 12 & 14 (Deterministic Logging & Human Oversight)",
            &[
                "Article 12(1): Automatic append-only hash-chained event recording (Strata + Reflex Ledger)",
                "Article 14(4): Deterministic human-oversight stop gates & 15-minute Operator permits",
                "Article 14(4)(e): Immediate mid-session Execution Lease emergency halt (`continue: false`)",
            ],
        ),
        ComplianceStandard::Soc2 => (
            "SOC 2 Type II CC8.1 & ISO 27001 A.8.32 (Change Management & Code Provenance)",
            &[
                "CC8.1: Signed commit receipts & git proof notes (`refs/notes/vestige-proof`)",
                "CC8.1: Deterministic pre-merge Zombie Regression & Chesterton's Fence gates",
                "A.8.32: Local-only execution with zero source-code upload to external AI clouds",
            ],
        ),
        ComplianceStandard::Finra4511 => (
            "FINRA Rule 4511 & SEC Rule 17a-4(f) (WORM Immutable Books & Records)",
            &[
                "SEC 17a-4(f)(2): Append-only hash-chained WORM Strata segments & Ed25519 receipts",
                "FINRA 4511(c): Serialized audit index with tamper-evident BLAKE3 WORM seal",
                "Supervision 3110: Fail-closed pre-execution Operator stop receipts & single-use permits",
            ],
        ),
        ComplianceStandard::OtelGenAi => (
            "OpenTelemetry GenAI Semantic Conventions (Deterministic Agent Audit Spans)",
            &[
                "gen_ai.system=vestige.strata: Local deterministic control-plane telemetry",
                "vestige.gate.*: Per-call pre-execution authority spans with SHA-256 receipt digests",
                "Zero cloud egress: Offline JSON span export ready for local OTLP collectors",
            ],
        ),
    };
    let digest_src = format!(
        "compliance:{label}:{}:{}:{}:{}",
        card.strata_segments, card.chain_checked, card.stops_recorded, card.proof_notes_commits
    );
    ComplianceAnnex {
        standard: label.to_string(),
        generated_at: Utc::now().to_rfc3339(),
        controls: raw_controls.iter().map(|s| (*s).to_string()).collect(),
        strata_segments: card.strata_segments,
        strata_bytes: card.strata_bytes,
        reflex_chain_checked: card.chain_checked,
        reflex_chain_breaks: card.chain_breaks,
        operator_stops_recorded: card.stops_recorded,
        operator_resolutions_recorded: card.resolutions_recorded,
        signed_git_proof_commits: card.proof_notes_commits,
        execution_lease_active: card.lease_active,
        annex_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    }
}

pub fn export_otel_genai_spans_json(data_dir: &Path, service_name: &str) -> Value {
    let card = collect_proof_card(data_dir, None, "30d");
    json!({
        "resource": {
            "service.name": service_name,
            "vestige.strata_segments": card.strata_segments,
            "vestige.strata_bytes": card.strata_bytes,
        },
        "scopeSpans": [{
            "scope": { "name": "vestige-mcp", "version": env!("CARGO_PKG_VERSION") },
            "spans": [{
                "name": "vestige.control_plane.audit_window",
                "attributes": {
                    "gen_ai.system": "vestige.strata",
                    "vestige.reflex_chain_checked": card.chain_checked,
                    "vestige.reflex_chain_breaks": card.chain_breaks,
                    "vestige.operator_stops_recorded": card.stops_recorded,
                    "vestige.operator_resolutions_recorded": card.resolutions_recorded,
                    "vestige.execution_lease_active": card.lease_active,
                }
            }]
        }]
    })
}

pub fn render_compliance_markdown(a: &ComplianceAnnex) -> String {
    let mut md = format!(
        "# Vestige Deterministic Compliance Annex\n\n**Standard:** {}\n**Generated:** {}\n\n\
         | Evidence Metric | Verified Local Value |\n| :--- | :--- |\n\
         | Strata Log Segments | {} ({} bytes) |\n\
         | Reflex Hash Chain | {} links checked, {} breaks |\n\
         | Operator Guard Stops | {} recorded, {} closed with receipts |\n\
         | Signed Git Proof Commits | {} (`refs/notes/vestige-proof`) |\n\
         | Execution Lease Armed | {} |\n\
         | BLAKE3 Annex Digest | `{}` |\n\n\
         ## Mapped Controls\n\n",
        a.standard,
        a.generated_at,
        a.strata_segments,
        a.strata_bytes,
        a.reflex_chain_checked,
        a.reflex_chain_breaks,
        a.operator_stops_recorded,
        a.operator_resolutions_recorded,
        a.signed_git_proof_commits,
        a.execution_lease_active,
        a.annex_digest_blake3,
    );
    for c in &a.controls {
        let _ = writeln!(md, "- {c}");
    }
    md
}

#[derive(Debug, Clone, Serialize)]
pub struct ShadowAiFileHit {
    pub path: String,
    pub unicode_smuggling_hits: usize,
    pub secret_hits: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShadowAiReport {
    pub root: String,
    pub repos_scanned: usize,
    pub agent_config_files_found: usize,
    pub high_risk_files: usize,
    pub findings: Vec<ShadowAiFileHit>,
}

pub fn run_shadow_ai_audit(root: &Path) -> ShadowAiReport {
    const CONFIG_NAMES: &[&str] = &[
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".cursorrules",
        ".clinerules",
        ".mcp.json",
    ];
    let mut repo_roots: Vec<PathBuf> = Vec::new();
    if root.join(".git").exists() {
        repo_roots.push(root.to_path_buf());
    } else if let Ok(entries) = fs::read_dir(root) {
        repo_roots.extend(
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join(".git").exists()),
        );
    }
    if repo_roots.is_empty() && root.is_dir() {
        repo_roots.push(root.to_path_buf());
    }

    let mut findings = Vec::new();
    let mut high_risk = 0usize;
    for rr in &repo_roots {
        for name in CONFIG_NAMES {
            let p = rr.join(name);
            if !p.is_file() {
                continue;
            }
            let body = fs::read_to_string(&p).unwrap_or_default();
            let u = scan_concealed_unicode(&body).len();
            let s = blocking_secret_count(&body);
            if u > 0 || s > 0 {
                high_risk += 1;
            }
            findings.push(ShadowAiFileHit {
                path: p.display().to_string(),
                unicode_smuggling_hits: u,
                secret_hits: s,
            });
        }
    }
    ShadowAiReport {
        root: root.display().to_string(),
        repos_scanned: repo_roots.len(),
        agent_config_files_found: findings.len(),
        high_risk_files: high_risk,
        findings,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct UninstallReport {
    pub dry_run: bool,
    pub removed_items: Vec<String>,
}

pub fn run_clean_uninstall(
    data_dir: &Path,
    repo: Option<&Path>,
    dry_run: bool,
) -> Result<UninstallReport, String> {
    let mut removed = Vec::new();
    if let Some(r) = repo {
        for key in [
            "alias.vblame",
            "alias.bisect-prove",
            "merge.vestige-guard.name",
            "merge.vestige-guard.driver",
        ] {
            if git_stdout(r, &["config", "--get", key]).is_ok() {
                if !dry_run {
                    let _ = git_stdout(r, &["config", "--unset-all", key]);
                }
                removed.push(format!("git config {key}"));
            }
        }
        let attrs = r.join(".gitattributes");
        if let Ok(body) = fs::read_to_string(&attrs) {
            let filtered: Vec<&str> = body
                .lines()
                .filter(|l| !l.contains("merge=vestige-guard"))
                .collect();
            if filtered.len() != body.lines().count() {
                if !dry_run {
                    let next = if filtered.is_empty() {
                        String::new()
                    } else {
                        format!("{}\n", filtered.join("\n"))
                    };
                    fs::write(&attrs, next)
                        .map_err(|e| format!("clean {}: {e}", attrs.display()))?;
                }
                removed.push(".gitattributes vestige-guard entries".into());
            }
        }
        let hooks_dir = git_stdout(r, &["rev-parse", "--git-path", "hooks"])
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || r.join(".git").join("hooks"),
                |p| {
                    let pb = PathBuf::from(&p);
                    if pb.is_absolute() { pb } else { r.join(pb) }
                },
            );
        for hook_name in [
            "pre-commit",
            "commit-msg",
            "applypatch-msg",
            "post-commit",
            "post-rewrite",
            "prepare-commit-msg",
        ] {
            let hp = hooks_dir.join(hook_name);
            let backup = hooks_dir.join(format!("{hook_name}.pre-vestige"));
            if let Ok(body) = fs::read_to_string(&hp)
                && body.to_ascii_lowercase().contains("vestige")
            {
                if !dry_run {
                    if backup.exists() {
                        let _ = fs::rename(&backup, &hp);
                    } else {
                        let _ = fs::remove_file(&hp);
                    }
                }
                if backup.exists() {
                    removed.push(format!(
                        "{} (restored {hook_name}.pre-vestige)",
                        hp.display()
                    ));
                } else {
                    removed.push(hp.display().to_string());
                }
            }
        }
    }

    for path in [
        lease::lease_path(data_dir),
        lease::steer_path(data_dir),
        lease::mutex_path(data_dir),
    ] {
        if path.exists() {
            if !dry_run {
                let _ = fs::remove_file(&path);
            }
            removed.push(path.display().to_string());
        }
    }

    Ok(UninstallReport {
        dry_run,
        removed_items: removed,
    })
}
