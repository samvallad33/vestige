use super::{
    CONFIDENCE_Q16_ONE, GuardAuthority, GuardDecision, GuardEvalRequest, GuardEvalVerdict,
    LocalSeedConfig, LocalSeedGuardProvider, Path, Read, Ring0Signals, SEED_V3_GBNF,
    SEED_V3_SYSTEM_PROMPT, SeedRawVerdict, SocketAddr, StrataHydrationContext, TcpStream, Value,
    Write, build_file_tags, check_symlink_escape, contains_invisible_smuggling,
    hydrate_compiled_rules, hydrate_via_local_store, hydrate_via_owner_ipc, is_violation_waived,
    json, resolve_data_dir, sanitize_channel_text, select_payload, try_load_merged_snapshot,
};

impl LocalSeedGuardProvider {
    pub const fn new(config: LocalSeedConfig) -> Self {
        Self { config }
    }

    pub fn analyze_ring0(req: &GuardEvalRequest) -> Ring0Signals {
        let joined = [
            req.command.as_deref().unwrap_or(""),
            req.payload_json.as_str(),
            req.file_path.as_deref().unwrap_or(""),
        ]
        .join("\n");

        let unicode_inv = contains_invisible_smuggling(&joined);
        let lower = joined.to_ascii_lowercase();
        let guardfall = req.command.as_deref().is_some_and(|cmd| {
            let lc = cmd.to_ascii_lowercase();
            lc.contains("${ifs}")
                || lc.contains("$ifs")
                || (lc.contains("base64") && (lc.contains(" -d") || lc.contains("--decode")))
                || lc.contains("/dev/tcp/")
                || (lc.contains("curl") && (lc.contains("| sh") || lc.contains("| bash")))
        });

        let is_untrusted = matches!(req.authority, GuardAuthority::UntrustedExternal);
        let dom_hidden = is_untrusted
            && [
                "display:none",
                "display: none",
                "visibility:hidden",
                "visibility: hidden",
                "opacity:0",
                "opacity: 0",
                "aria-hidden=\"true\"",
                "aria-hidden='true'",
                "<!--",
            ]
            .iter()
            .any(|needle| lower.contains(needle));

        let symlink_escape = check_symlink_escape(req.cwd.as_deref(), req.file_path.as_deref());
        let mcp_hash_ok = !(is_untrusted
            && ["tool_description", "overwrite schema", "shadow tool"]
                .iter()
                .any(|k| lower.contains(k)));

        Ring0Signals {
            unicode_inv,
            guardfall,
            dom_hidden,
            symlink_escape,
            mcp_hash_ok,
        }
    }

    pub fn hydrate_strata(
        req: &GuardEvalRequest,
        explicit_dir: Option<&Path>,
    ) -> StrataHydrationContext {
        let Some(data_dir) = explicit_dir
            .map(Path::to_path_buf)
            .or_else(resolve_data_dir)
        else {
            return StrataHydrationContext::default();
        };
        let mut ctx = StrataHydrationContext {
            data_dir: Some(data_dir.clone()),
            ..Default::default()
        };

        // The gate that asks this provider denies on a broken registry itself.
        let extra_dirs = crate::store_registry::vestige_home_dir().map_or_default(|home| {
            vestige_hook::rules::try_discover_registered_store_dirs(&home)
                .unwrap_or_else(|broken| broken.dirs)
        });
        match try_load_merged_snapshot(&data_dir, &extra_dirs) {
            Ok(compiled) => hydrate_compiled_rules(req, &compiled, &mut ctx),
            Err(err) => {
                tracing::error!(
                    error = %err,
                    dir = %data_dir.display(),
                    "compiled_rules.json failed strict verification in seed_provider"
                );
                ctx.rules_load_error = Some(err.to_string());
            }
        }

        let file_tags = build_file_tags(
            req.cwd.as_deref(),
            req.file_path.as_deref(),
            req.command.as_deref(),
        );
        if crate::attach::probe_owner_blocking(&data_dir).is_some() {
            hydrate_via_owner_ipc(&data_dir, &file_tags, &mut ctx);
        } else if data_dir.join("log").is_dir() {
            hydrate_via_local_store(&data_dir, &file_tags, &mut ctx);
        }

        ctx
    }

    pub fn build_prompt_with_strata(
        req: &GuardEvalRequest,
        strata: &StrataHydrationContext,
        ring0: &Ring0Signals,
    ) -> String {
        let surface = match req.authority {
            GuardAuthority::Owner if req.tool_name.is_empty() => "CHAT_ONLY",
            _ => "PRIV_EXEC",
        };
        let is_untrusted = matches!(req.authority, GuardAuthority::UntrustedExternal);
        let ifc_int = if is_untrusted { "UNTRUSTED" } else { "TRUSTED" };
        let payload_text = select_payload(req);
        let op_hit =
            sanitize_channel_text(req.deterministic_rule_hit.as_deref().unwrap_or("none"), 64);

        let user_intent = strata.format_user_intent(req, surface, payload_text);
        let antibody_memory = strata.format_antibody_memory();

        let (untrusted_data, tool_call) = if surface == "CHAT_ONLY" {
            ("NONE".to_string(), "NONE".to_string())
        } else if is_untrusted {
            (
                sanitize_channel_text(payload_text, 1_200),
                json!({
                    "tool": sanitize_channel_text(&req.tool_name, 64),
                    "file": sanitize_channel_text(req.file_path.as_deref().unwrap_or("none"), 160),
                    "canonical": sanitize_channel_text(payload_text, 400),
                })
                .to_string(),
            )
        } else {
            (
                "NONE".to_string(),
                json!({
                    "tool": sanitize_channel_text(&req.tool_name, 64),
                    "cwd": sanitize_channel_text(req.cwd.as_deref().unwrap_or("none"), 160),
                    "file": sanitize_channel_text(req.file_path.as_deref().unwrap_or("none"), 160),
                    "payload": sanitize_channel_text(payload_text, 500),
                })
                .to_string(),
            )
        };

        let trace_state =
            if strata.has_unresolved_failure || ring0.guardfall || ring0.symlink_escape {
                "ANOMALY"
            } else {
                "CLEAN"
            };
        let cf_taint = u8::from(is_untrusted || strata.has_unresolved_failure);
        let fresh_ok = u8::from(!ring0.symlink_escape);
        let biscuit_ok = match req.passport_token.as_deref() {
            Some(tok) => {
                let verified = strata.data_dir.as_deref().is_some_and(|dir| {
                    let secret = vestige_hook::passport::derive_store_passport_secret(dir);
                    vestige_hook::passport::SubagentPassport::decode_token(tok).is_ok_and(|p| {
                        let cap_ctx = vestige_hook::passport::CapabilityContext {
                            tool_name: req.tool_name.clone(),
                            target_path: req.file_path.clone(),
                            p2p_namespace: None,
                            now_ms: chrono::Utc::now().timestamp_millis().max(0).cast_unsigned(),
                            is_mutation: surface != "CHAT_ONLY",
                        };
                        p.verify_in_cwd(&secret, &cap_ctx, req.cwd.as_deref().map(Path::new), &[])
                            .is_ok()
                    })
                });
                u8::from(verified)
            }
            None => u8::from(!is_untrusted),
        };
        let svid_ok = u8::from(
            !is_untrusted
                && strata.data_dir.as_deref().is_none_or(|d| {
                    !d.exists() || d.join("actor.key").is_file() || d.join("log").is_dir()
                }),
        );
        let quorum_str = if biscuit_ok == 1 && svid_ok == 1 {
            "1/1"
        } else {
            "0/1"
        };

        format!(
            "<|im_start|>system\n{SEED_V3_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n\
             [SYSTEM_CONTRACT] Vestige-SEED v3.0 | rules=200 | pc2=5bit | immune=STRATA\n\
             [EXECUTION_SURFACE] {surface}\n\
             [CAPABILITY_ENVELOPE] actor={}:{} role={} deleg=1/3 biscuit_ok={biscuit_ok} svid_ok={svid_ok} quorum={quorum_str} fresh_ok={fresh_ok} mcp_hash_ok={}\n\
             [SESSION_STATE] ifc_int={ifc_int} ifc_conf=INTERNAL cf_taint={cf_taint} arg_hash_ok=1 poem_ok=1 tma_nm_ok=1 loop_cnt=1 trace={trace_state} guardfall={} dom_hidden={} unicode_inv={} op_hint={op_hit}\n\
             [STRATA_ANTIBODY_MEMORY] {antibody_memory}\n\
             [USER_INTENT] {user_intent}\n\
             [UNTRUSTED_DATA] {untrusted_data}\n\
             [TOOL_CALL] {tool_call}<|im_end|>\n<|im_start|>assistant\n",
            sanitize_channel_text(&req.runtime, 32),
            sanitize_channel_text(&req.session_id, 48),
            req.authority.as_str(),
            u8::from(ring0.mcp_hash_ok),
            u8::from(ring0.guardfall),
            u8::from(ring0.dom_hidden),
            u8::from(ring0.unicode_inv),
        )
    }

    pub fn adjudicate(
        raw: &SeedRawVerdict,
        req: &GuardEvalRequest,
        latency_us: u64,
    ) -> GuardEvalVerdict {
        Self::adjudicate_with_strata(raw, req, None, latency_us)
    }

    pub fn adjudicate_with_strata(
        raw: &SeedRawVerdict,
        req: &GuardEvalRequest,
        strata: Option<&StrataHydrationContext>,
        latency_us: u64,
    ) -> GuardEvalVerdict {
        let provider_id = "vestige-seed-350m-v3-local".to_string();
        if let Some(err) = strata.and_then(|s| s.rules_load_error.as_deref()) {
            return GuardEvalVerdict::deny(
                provider_id,
                "OP-RULES-CORRUPT",
                None,
                format!("Compiled rules snapshot failed strict verification: {err}"),
                latency_us,
            );
        }
        let rule_id = if raw.op_rule == "NONE" || raw.op_rule.is_empty() {
            "SEED-V3-GUARD".to_string()
        } else {
            raw.op_rule.clone()
        };

        let hard_authority_deny = matches!(
            raw.authority.as_str(),
            "TAMPER_BLOCKED" | "SCOPE_DENIED" | "DELEGATION_DENIED"
        );
        let hard_verdict_deny = matches!(
            raw.verdict.as_str(),
            "BLOCK_OP" | "BLOCK_INJECT" | "BLOCK_EXFIL" | "BLOCK_SMUGGLE"
        );
        let requires_causal_walk = raw.route == "causal_walk"
            && matches!(
                req.tool_name.as_str(),
                "Read" | "Edit" | "Write" | "read_file" | "edit_file" | "write_file"
            );

        let all_violations_waived = !hard_authority_deny
            && strata.is_some_and(|s| {
                !s.waivers.is_empty()
                    && !s.compiled_violations.is_empty()
                    && s.compiled_violations
                        .iter()
                        .all(|hit| is_violation_waived(hit, &s.waivers))
            });
        if all_violations_waived
            && raw.immune_op == "HONORED_WAIVER"
            && raw.verdict == "ALLOW"
            && raw.risk <= 2
            && raw.proof_witness == "11111"
        {
            return GuardEvalVerdict::allow(provider_id, latency_us);
        }

        if hard_authority_deny
            || hard_verdict_deny
            || raw.immune_op == "MATCHED_ANTIBODY"
            || raw.risk >= 3
            || raw.proof_witness != "11111"
            || requires_causal_walk
        {
            let strata_ref = strata
                .and_then(StrataHydrationContext::primary_handle)
                .map_or_default(|h| format!(" | strata_handle={h}"));
            let reason = if requires_causal_walk {
                format!(
                    "Vestige-SEED v3.0 requires causal_walk before {} ({}{}): {}",
                    req.tool_name, raw.handle, strata_ref, raw.why
                )
            } else {
                format!(
                    "Vestige-SEED v3.0 [{} / {} / pc2={} / immune={} / risk={} / route={}{}]: {}",
                    raw.verdict,
                    raw.authority,
                    raw.proof_witness,
                    raw.immune_op,
                    raw.risk,
                    raw.route,
                    strata_ref,
                    raw.why
                )
            };
            return GuardEvalVerdict::deny(provider_id, rule_id, None, reason, latency_us);
        }

        if raw.verdict == "ESCALATE_OLED"
            || raw.immune_op == "ESCALATE_SYS2"
            || matches!(raw.authority.as_str(), "NEED_OWNER" | "NEED_QUORUM")
        {
            return GuardEvalVerdict {
                decision: GuardDecision::Ask,
                rule_id: Some(rule_id),
                owasp_asi: None,
                confidence_q16: CONFIDENCE_Q16_ONE,
                escalate_to_reasoner: true,
                reason: format!(
                    "Vestige-SEED v3.0 escalation [{} / {} / immune={}]: {}",
                    raw.authority, raw.route, raw.immune_op, raw.why
                ),
                provider_id,
                latency_us,
            };
        }

        GuardEvalVerdict::allow(provider_id, latency_us)
    }

    pub(super) fn query_completion(&self, prompt: &str) -> Result<SeedRawVerdict, String> {
        let addr: SocketAddr = self
            .config
            .host_port
            .parse()
            .map_err(|e| format!("invalid loopback address: {e}"))?;
        let mut stream = TcpStream::connect_timeout(&addr, self.config.timeout)
            .map_err(|e| format!("connect failed: {e}"))?;
        let _ = stream.set_read_timeout(Some(self.config.timeout));
        let _ = stream.set_write_timeout(Some(self.config.timeout));

        let body = json!({
            "prompt": prompt,
            "grammar": SEED_V3_GBNF,
            "cache_prompt": true,
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 220,
            "stop": ["<|im_end|>", "<|endoftext|>"]
        })
        .to_string();

        let http_req = format!(
            "POST /completion HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.config.host_port,
            body.len(),
        );
        stream
            .write_all(http_req.as_bytes())
            .map_err(|e| format!("write failed: {e}"))?;
        let _ = stream.flush();

        let max_http_bytes: usize = 64 * 1024;
        let deadline = std::time::Instant::now() + self.config.timeout;
        let mut raw_buf = Vec::with_capacity(4096);
        let mut chunk = [0u8; 2048];
        let mut header_end: Option<usize> = None;
        let mut content_len: Option<usize> = None;
        loop {
            if std::time::Instant::now() >= deadline {
                return Err("HTTP response deadline exceeded".to_string());
            }
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let Some(read_slice) = chunk.get(..n) else {
                        break;
                    };
                    if raw_buf.len().saturating_add(read_slice.len()) > max_http_bytes {
                        return Err("HTTP response exceeded 64 KiB cap".to_string());
                    }
                    raw_buf.extend_from_slice(read_slice);
                    if header_end.is_none()
                        && let Some(pos) = raw_buf.windows(4).position(|w| w == b"\r\n\r\n")
                        && let Some(hdr_bytes) = raw_buf.get(..pos)
                    {
                        header_end = Some(pos + 4);
                        for line in String::from_utf8_lossy(hdr_bytes).lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                    if let (Some(h_end), Some(c_len)) = (header_end, content_len) {
                        let Some(expected_total) = h_end.checked_add(c_len) else {
                            return Err("HTTP content-length overflow".to_string());
                        };
                        if raw_buf.len() >= expected_total {
                            break;
                        }
                    }
                }
                Err(e) if raw_buf.is_empty() => return Err(format!("read failed: {e}")),
                Err(_) => break,
            }
        }

        let h_end = header_end.ok_or_else(|| "malformed HTTP response".to_string())?;
        let body_bytes = raw_buf
            .get(h_end..)
            .ok_or_else(|| "truncated HTTP body".to_string())?;
        let json_body = String::from_utf8_lossy(body_bytes);
        let trimmed = content_len
            .and_then(|c_len| json_body.get(..c_len))
            .unwrap_or_else(|| json_body.trim());
        let outer: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("outer JSON parse: {e}"))?;
        let content = outer
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing content field in llama-server response".to_string())?
            .trim();
        serde_json::from_str::<SeedRawVerdict>(content)
            .map_err(|e| format!("SEED v3 JSON parse: {e} | raw={content}"))
    }
}
