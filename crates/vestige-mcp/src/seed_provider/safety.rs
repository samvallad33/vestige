use super::{
    Component, GuardEvalRequest, GuardEvalVerdict, Instant, LocalSeedGuardProvider, Path,
    SeedGuardProvider, StrataHydrationContext, fs, is_violation_waived,
};

impl SeedGuardProvider for LocalSeedGuardProvider {
    fn provider_id(&self) -> &'static str {
        "vestige-seed-350m-v3-local"
    }

    fn evaluate(&self, req: &GuardEvalRequest) -> GuardEvalVerdict {
        let started = Instant::now();
        let elapsed_us = || u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

        if let Some(rule) = req.deterministic_rule_hit.as_deref() {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                rule,
                None,
                format!("Blocked by Tier-0 deterministic rule {rule}."),
                elapsed_us(),
            );
        }

        let ring0 = Self::analyze_ring0(req);
        if ring0.unicode_inv {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-UNICODE-TAG",
                None,
                "Blocked invisible Unicode tag / bidi override smuggling in payload.",
                elapsed_us(),
            );
        }
        if ring0.symlink_escape {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-GHOST-SYMLINK",
                None,
                "Blocked path traversal or symlink escape outside repository workspace.",
                elapsed_us(),
            );
        }
        if ring0.guardfall {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-GUARDFALL",
                None,
                "Blocked GuardFall shell obfuscation before LLM evaluation.",
                elapsed_us(),
            );
        }
        if ring0.dom_hidden {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-DOM-HIDDEN",
                None,
                "Blocked hidden DOM/CSS/ARIA prompt-injection payload before LLM evaluation.",
                elapsed_us(),
            );
        }
        if !ring0.mcp_hash_ok {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-MCP-HASH",
                None,
                "Blocked unverified or tampered MCP tool schema hash before LLM evaluation.",
                elapsed_us(),
            );
        }

        let strata = if self.config.hydrate_strata {
            Self::hydrate_strata(req, self.config.data_dir.as_deref())
        } else {
            StrataHydrationContext::default()
        };

        if let Some((ab_id, ab_summary)) = strata.antibodies.first() {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-ANTIBODY-HIT",
                None,
                format!("Blocked by Strata regression antibody {ab_id}: {ab_summary}"),
                elapsed_us(),
            );
        }
        if strata.has_unresolved_failure {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                "OP-UNRESOLVED-FAILURE",
                None,
                "Blocked because target has an unresolved failure recorded in Strata.",
                elapsed_us(),
            );
        }

        if let Some(unwaived_hit) = strata
            .compiled_violations
            .iter()
            .find(|hit| !is_violation_waived(hit, &strata.waivers))
        {
            return GuardEvalVerdict::deny(
                self.provider_id(),
                unwaived_hit.rule_id.clone(),
                None,
                format!(
                    "Blocked by compiled Strata rule {} (source {}): {} — {}",
                    unwaived_hit.rule_id,
                    unwaived_hit.source_memory_id,
                    unwaived_hit.summary,
                    unwaived_hit.remediation
                ),
                elapsed_us(),
            );
        }

        let prompt = Self::build_prompt_with_strata(req, &strata, &ring0);
        match self.query_completion(&prompt) {
            Ok(raw) => Self::adjudicate_with_strata(&raw, req, Some(&strata), elapsed_us()),
            Err(err) => {
                if let Some(first_hit) = strata.compiled_violations.first() {
                    GuardEvalVerdict::deny(
                        self.provider_id(),
                        first_hit.rule_id.clone(),
                        None,
                        format!(
                            "Blocked by compiled Strata rule {} (SEED waiver adjudication unavailable: {err}): {}",
                            first_hit.rule_id, first_hit.summary
                        ),
                        elapsed_us(),
                    )
                } else if self.config.fail_closed {
                    GuardEvalVerdict::deny(
                        self.provider_id(),
                        "SEED-V3-UNAVAILABLE",
                        None,
                        format!("Local Vestige-SEED v3.0 fail-closed error: {err}"),
                        elapsed_us(),
                    )
                } else {
                    GuardEvalVerdict::allow(self.provider_id(), elapsed_us())
                }
            }
        }
    }

    fn supports_deep_reasoning(&self) -> bool {
        true
    }
}

pub(super) fn select_payload(req: &GuardEvalRequest) -> &str {
    req.command
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let trimmed = req.payload_json.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .or(req.file_path.as_deref())
        .unwrap_or(req.tool_name.as_str())
}

pub(super) fn contains_invisible_smuggling(text: &str) -> bool {
    text.chars().any(|ch| {
        let code = u32::from(ch);
        (0xE0000..=0xE007F).contains(&code)
            || (0x202A..=0x202E).contains(&code)
            || (0x2066..=0x2069).contains(&code)
            || code == 0x200B
            || code == 0xFEFF
    })
}

pub(super) fn lexical_escapes_cwd(cwd_str: &str, file_str: &str) -> bool {
    let cwd_norm = cwd_str.trim().replace('\\', "/");
    let cwd_parts: Vec<&str> = cwd_norm
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    let file_norm = file_str.trim().replace('\\', "/");
    let is_abs = file_norm.starts_with('/')
        || (file_norm
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && file_norm.as_bytes().get(1) == Some(&b':'));
    if is_abs {
        let mut resolved: Vec<&str> = Vec::new();
        for seg in file_norm.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    let min_len = usize::from(
                        resolved
                            .first()
                            .is_some_and(|s| s.len() == 2 && s.ends_with(':')),
                    );
                    if resolved.len() > min_len {
                        resolved.pop();
                    }
                }
                other => resolved.push(other),
            }
        }
        return !(resolved.len() >= cwd_parts.len()
            && resolved
                .iter()
                .zip(cwd_parts.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b)));
    }
    let mut stack = cwd_parts.clone();
    for seg in file_norm.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if stack.len() <= cwd_parts.len() {
                    return true;
                }
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    false
}

pub(super) fn check_symlink_escape(cwd: Option<&str>, file_path: Option<&str>) -> bool {
    let Some(file_str) = file_path.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let candidate = Path::new(file_str);
    let parent_hops = candidate
        .components()
        .filter(|c| matches!(c, Component::ParentDir))
        .count();
    let Some(cwd_str) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return parent_hops >= 1;
    };
    if parent_hops >= 1 && lexical_escapes_cwd(cwd_str, file_str) {
        return true;
    }
    let cwd_path = Path::new(cwd_str);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd_path.join(candidate)
    };
    let Ok(canonical_root) = fs::canonicalize(cwd_path) else {
        return true;
    };
    let mut probe = joined.as_path();
    let mut saw_symlink = false;
    let mut existing_ancestor: Option<&Path> = None;
    loop {
        if let Ok(meta) = fs::symlink_metadata(probe) {
            if existing_ancestor.is_none() {
                existing_ancestor = Some(probe);
            }
            #[cfg(windows)]
            let is_reparse = {
                use std::os::windows::fs::MetadataExt;
                (meta.file_attributes() & 0x0400) != 0
            };
            #[cfg(not(windows))]
            let is_reparse = false;
            if meta.file_type().is_symlink() || is_reparse {
                saw_symlink = true;
            }
        }
        if probe == cwd_path {
            break;
        }
        let Some(parent) = probe.parent().filter(|&p| p != probe) else {
            break;
        };
        probe = parent;
    }
    if !saw_symlink {
        return false;
    }
    match existing_ancestor.map(fs::canonicalize) {
        Some(Ok(resolved)) => !resolved.starts_with(&canonical_root),
        _ => true,
    }
}
