use super::*;

pub(super) fn heal_poc(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    let repo_path = PathBuf::from(
        str_arg(args, "repoPath").ok_or("heal source=poc requires repoPath (the target repo)")?,
    );
    if !repo_path.is_dir() {
        return Err(format!(
            "repoPath {} is not a directory",
            repo_path.display()
        ));
    }
    let mut heal_args = args.clone();
    if args.get("scope").is_none()
        && args.get("includeCrossScope").is_none()
        && let Some(obj) = heal_args.as_object_mut()
    {
        obj.insert("includeCrossScope".to_string(), json!(true));
    }
    let scope = scope_arg(&heal_args)?;
    let limit = limit_arg(args, 3);
    let test_command = str_arg(args, "testCommand").map(str::to_string);
    let evidence_url = str_arg(args, "evidenceUrl")
        .ok_or("heal source=poc requires evidenceUrl: the https URL this lead tracks (the issue or the repo)")?
        .to_string();

    let mut request = propose_request(&heal_args)?;
    request.lens = engine::Lens::Bridge;
    request.cursor = None;
    request.scope = scope;
    let bounty_before = engine::bounty(storage.as_ref(), &request)?;

    let mut leads: Vec<(String, String)> = Vec::new();
    for lane in [
        "needsPocLanes",
        "neverComposedLanes",
        "alreadyComposedLanes",
    ] {
        if let Some(list) = bounty_before.get(lane).and_then(Value::as_array) {
            for entry in list {
                if let (Some(f), Some(s)) = (str_arg(entry, "firstId"), str_arg(entry, "secondId"))
                {
                    let pair = (f.to_string(), s.to_string());
                    if !leads.contains(&pair) {
                        leads.push(pair);
                    }
                }
            }
        }
    }
    if leads.is_empty() {
        return Err(
            "no bounty leads in this scope to prove: weave a pair first or widen the scope".into(),
        );
    }
    leads.truncate(limit);

    let ((classification, output), command_line) = run_suite(&repo_path, test_command.as_deref());
    let runs_dir = storage.sidecar_dir("heal-runs");
    std::fs::create_dir_all(&runs_dir)
        .map_err(|e| format!("could not create {}: {e}", runs_dir.display()))?;
    let now_utc = Utc::now();
    let log_path = runs_dir.join(format!(
        "poc-{}-{:09}.log",
        now_utc.format("%Y%m%d-%H%M%S"),
        now_utc.timestamp_subsec_nanos()
    ));
    let redacted_bytes =
        crate::tools::precedent::mask_secrets(&String::from_utf8_lossy(&output)).into_bytes();
    std::fs::write(&log_path, &redacted_bytes)
        .map_err(|e| format!("could not write {}: {e}", log_path.display()))?;
    let output_sha = sha256_hex(&redacted_bytes);
    let outcome = match classification {
        0 => "submitted",
        1 => "dead_end",
        _ => "needs_poc",
    };

    let evidence = parse_evidence_ext(Some(&json!([{
        "url": evidence_url,
        "sha256": output_sha,
        "retrievedAt": Utc::now().to_rfc3339(),
        "note": format!(
            "PoC run `{command_line}` exit={classification} in {}; log: {}",
            repo_path.display(),
            log_path.display()
        ),
    }])))?;
    let woven: Vec<Value> = leads
        .iter()
        .map(|(first, second)| {
            match engine::weave_with_evidence(
                storage.as_ref(),
                first,
                second,
                outcome,
                Some("bridge"),
                &evidence,
            ) {
                Ok(record) => json!({
                    "firstId": first,
                    "secondId": second,
                    "outcome": outcome,
                    "recordId": record.get("recordId").cloned().unwrap_or(Value::Null),
                }),
                Err(err) => json!({
                    "firstId": first, "secondId": second, "outcome": "skipped", "error": err,
                }),
            }
        })
        .collect();
    let bounty_after = engine::bounty(storage.as_ref(), &request)?;
    Ok(json!({
        "mode": "heal",
        "source": "poc",
        "suite": {
            "command": command_line,
            "exit": classification,
            "outcome": outcome,
            "logPath": log_path.display().to_string(),
            "logSha256": output_sha,
        },
        "leadsProven": leads.len(),
        "woven": woven,
        "bountyAfter": bounty_after,
        "note": "exit 0 wove submitted (repro runs); a clean test failure wove dead_end (no repro); a suite that could not run wove needs_poc. The sha256 evidence attaches the test to every lead. Future propose and bounty calls weigh these outcomes."
    }))
}

pub(super) fn is_valid_github_slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 100
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub(super) fn heal_github(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    let issue_url = str_arg(args, "issueUrl")
        .ok_or("heal source=github requires issueUrl: the linked issue or pull request")?
        .to_string();
    let first_id = str_arg(args, "firstId")
        .or_else(|| str_arg(args, "first_id"))
        .ok_or("heal source=github requires firstId (or first_id): the lead pair to weave the verdict onto")?
        .to_string();
    let second_id = str_arg(args, "secondId")
        .or_else(|| str_arg(args, "second_id"))
        .ok_or("heal source=github requires secondId (or second_id): the lead pair to weave the verdict onto")?
        .to_string();

    let url_no_q = issue_url
        .split(['?', '#'])
        .next()
        .unwrap_or(&issue_url)
        .trim()
        .trim_end_matches('/');
    let parts: Vec<&str> = url_no_q.split('/').collect();
    let (owner, name, kind, number_raw) = match parts.as_slice() {
        [.., host, o, n, kind, num]
            if host.eq_ignore_ascii_case("github.com")
                && (*kind == "issues" || *kind == "pull") =>
        {
            (*o, *n, *kind, *num)
        }
        _ => {
            return Err(
                "issueUrl must be a https://github.com/<owner>/<repo>/(issues|pull)/<number> URL"
                    .into(),
            );
        }
    };
    if !is_valid_github_slug(owner) || !is_valid_github_slug(name) {
        return Err("issueUrl contains an invalid GitHub owner or repository slug".into());
    }
    let number: u64 = number_raw
        .parse()
        .map_err(|_| "issueUrl issue/pull number must be a positive integer".to_string())?;
    let issue_json = gh_json(&["api", &format!("repos/{owner}/{name}/issues/{number}")])?;
    let state = issue_json
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("open")
        .to_string();
    let state_reason = issue_json
        .get("state_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let html_url = issue_json
        .get("html_url")
        .and_then(Value::as_str)
        .unwrap_or(&issue_url)
        .to_string();

    let merged = kind == "pull"
        && gh_json(&["api", &format!("repos/{owner}/{name}/pulls/{number}")])
            .ok()
            .and_then(|pr| pr.get("merged").and_then(Value::as_bool))
            .unwrap_or(false);

    let triaged = state == "open"
        && gh_json(&[
            "api",
            &format!("repos/{owner}/{name}/issues/{number}/comments?per_page=20"),
        ])
        .ok()
        .and_then(|c| {
            c.as_array().map(|list| {
                list.iter().any(|item| {
                    matches!(
                        item.get("author_association").and_then(Value::as_str),
                        Some("OWNER" | "MEMBER" | "COLLABORATOR")
                    )
                })
            })
        })
        .unwrap_or(false);

    let (outcome, reason) = if state_reason.as_deref() == Some("duplicate") {
        ("duplicate_risk", "closed as a duplicate")
    } else if merged {
        ("accepted", "linked pull request was merged")
    } else if state == "closed" {
        ("rejected", "closed without a merged fix")
    } else if triaged {
        ("needs_poc", "maintainer triage reply on an open issue")
    } else {
        return Err(
            "no recorded state change to weave: the issue is open with no maintainer triage reply"
                .into(),
        );
    };

    let body_bytes = serde_json::to_vec(&issue_json).unwrap_or_default();
    let evidence = parse_evidence_ext(Some(&json!([{
        "url": html_url,
        "sha256": sha256_hex(&body_bytes),
        "retrievedAt": Utc::now().to_rfc3339(),
        "note": format!(
            "GitHub state: {state}{}; verdict mapped from recorded repository facts",
            state_reason.as_deref().map_or_default(|r| format!(" ({r})"))
        ),
    }])))?;
    let record = engine::weave_with_evidence(
        storage.as_ref(),
        &first_id,
        &second_id,
        outcome,
        Some("bridge"),
        &evidence,
    )?;

    Ok(json!({
        "mode": "heal",
        "source": "github",
        "issue": format!("{owner}/{name}#{number}"),
        "state": state,
        "stateReason": state_reason,
        "merged": merged,
        "triaged": triaged,
        "outcome": outcome,
        "reason": reason,
        "record": record,
        "note": "verdict mapped from recorded repository facts only: merge state, close reason and comment author association. Future propose and bounty calls weigh it."
    }))
}
