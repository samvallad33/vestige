use super::{
    DECISION_WHY_HEADER, DecisionWhy, HAS_DECISION_WHY_TAG, REJECTED_ALT_TAG_PREFIX, Value,
    canonicalize_code_spacing, canonicalize_code_untyped, collapse_single_line,
    contains_ident_bounded, extract_backticked_tokens, is_ident_only, parse_rejected_entry_str,
    parse_rejected_value, split_all_outside_backticks, strip_executable_code_only,
};

impl DecisionWhy {
    /// Parse a canonical `[DECISION-WHY]` block out of stored memory content.
    pub fn parse_from_content(content: &str) -> Option<Self> {
        let (_, block) = content.split_once(DECISION_WHY_HEADER)?;
        let mut root_cause = String::new();
        let mut invariant = String::new();
        let mut rejected_alternatives = Vec::new();
        let mut verification = String::new();
        let mut in_rejected = false;

        for raw_line in block.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line
                .strip_prefix("Root Cause:")
                .or_else(|| line.strip_prefix("Root cause:"))
            {
                in_rejected = false;
                root_cause = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Invariant:")
                .or_else(|| line.strip_prefix("invariant:"))
            {
                in_rejected = false;
                invariant = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Rejected Alternatives:")
                .or_else(|| line.strip_prefix("Rejected alternatives:"))
            {
                in_rejected = true;
                for part in split_all_outside_backticks(rest.trim(), ";")
                    .into_iter()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    rejected_alternatives.push(parse_rejected_entry_str(part));
                }
            } else if let Some(rest) = line
                .strip_prefix("Verification:")
                .or_else(|| line.strip_prefix("verification:"))
            {
                in_rejected = false;
                verification = collapse_single_line(rest);
            } else if in_rejected && (line.starts_with('-') || line.starts_with('*')) {
                rejected_alternatives.push(parse_rejected_entry_str(line));
            }
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    /// Extract optional Decision-Why fields from JSON arguments merged with inline content.
    pub fn from_args_or_content(raw: &Value, content: &str) -> Option<Self> {
        let sub = raw
            .get("decision_why")
            .or_else(|| raw.get("decisionWhy"))
            .filter(|v| v.is_object());
        let from_content = Self::parse_from_content(content);

        let get_field = |snake: &str, camel: &str, fallback: Option<&String>| -> String {
            sub.and_then(|s| s.get(snake).or_else(|| s.get(camel)))
                .or_else(|| raw.get(snake).or_else(|| raw.get(camel)))
                .and_then(Value::as_str)
                .map(collapse_single_line)
                .filter(|s| !s.is_empty())
                .or_else(|| fallback.filter(|s| !s.is_empty()).cloned())
                .unwrap_or_default()
        };

        let root_cause = get_field(
            "root_cause",
            "rootCause",
            from_content.as_ref().map(|c| &c.root_cause),
        );
        let invariant = get_field(
            "invariant",
            "invariant",
            from_content.as_ref().map(|c| &c.invariant),
        );
        let verification = get_field(
            "verification",
            "verification",
            from_content.as_ref().map(|c| &c.verification),
        );

        let mut rejected_alternatives = sub
            .and_then(|s| {
                s.get("rejected_alternatives")
                    .or_else(|| s.get("rejectedAlternatives"))
            })
            .or_else(|| {
                raw.get("rejected_alternatives")
                    .or_else(|| raw.get("rejectedAlternatives"))
            })
            .map_or_default(parse_rejected_value);
        if rejected_alternatives.is_empty()
            && let Some(ref parsed) = from_content
        {
            rejected_alternatives.clone_from(&parsed.rejected_alternatives);
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    pub(super) fn is_substantive_clause(
        s: &str,
        min_alnum_chars: usize,
        min_alnum_words: usize,
    ) -> bool {
        let trimmed = s.trim();
        trimmed.chars().filter(|c| c.is_alphanumeric()).count() >= min_alnum_chars
            && trimmed
                .split_whitespace()
                .filter(|w| w.chars().any(char::is_alphanumeric))
                .count()
                >= min_alnum_words
    }

    pub(super) fn is_substantive_verification(s: &str) -> bool {
        let trimmed = s.trim();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum_chars < 6 {
            return false;
        }
        let alnum_words = trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .count();
        let has_punct = trimmed
            .chars()
            .any(|c| matches!(c, ':' | '/' | '_' | '-' | '.' | '`'));
        alnum_words >= 2 || (alnum_chars >= 8 && has_punct)
    }

    pub fn validate_required(raw: &Value, content: &str) -> Result<Self, Vec<&'static str>> {
        Self::validate_required_ext(raw, content, false)
    }

    pub fn validate_required_ext(
        raw: &Value,
        content: &str,
        require_code_alt: bool,
    ) -> Result<Self, Vec<&'static str>> {
        let candidate = Self::from_args_or_content(raw, content).unwrap_or(Self {
            root_cause: String::new(),
            invariant: String::new(),
            rejected_alternatives: Vec::new(),
            verification: String::new(),
        });
        let mut errors = Vec::new();
        if !Self::is_substantive_clause(&candidate.root_cause, 8, 2) {
            errors.push("MISSING_DECISION_WHY_ROOT_CAUSE");
        }
        if !Self::is_substantive_clause(&candidate.invariant, 8, 2) {
            errors.push("MISSING_DECISION_WHY_INVARIANT");
        }
        let has_code_identifier = |alt: &str| -> bool {
            !extract_backticked_tokens(alt).is_empty()
                || alt
                    .chars()
                    .any(|c| matches!(c, '`' | '_' | ':' | '/' | '.' | '(' | ')'))
                || alt.split_whitespace().count() >= 2
        };
        let valid_rejected = !candidate.rejected_alternatives.is_empty()
            && candidate.rejected_alternatives.iter().all(|r| {
                r.alternative
                    .trim()
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count()
                    >= 2
                    && Self::is_substantive_clause(&r.why_rejected, 8, 2)
                    && !r
                        .alternative
                        .trim()
                        .eq_ignore_ascii_case(r.why_rejected.trim())
            })
            && (!require_code_alt
                || candidate
                    .rejected_alternatives
                    .iter()
                    .any(|r| has_code_identifier(&r.alternative)));
        if !valid_rejected {
            errors.push("MISSING_DECISION_WHY_REJECTED_ALTERNATIVES");
        }
        if !Self::is_substantive_verification(&candidate.verification) {
            errors.push("MISSING_DECISION_WHY_VERIFICATION");
        }
        if errors.is_empty() {
            Ok(candidate)
        } else {
            Err(errors)
        }
    }

    pub fn render_canonical_block(&self) -> String {
        let mut lines = Vec::with_capacity(5 + self.rejected_alternatives.len());
        lines.push(DECISION_WHY_HEADER.to_string());
        lines.push(format!(
            "Root Cause: {}",
            collapse_single_line(&self.root_cause)
        ));
        lines.push(format!(
            "Invariant: {}",
            collapse_single_line(&self.invariant)
        ));
        lines.push("Rejected Alternatives:".to_string());
        for item in &self.rejected_alternatives {
            lines.push(format!(
                "- {} => REJECTED: {}",
                collapse_single_line(&item.alternative),
                collapse_single_line(&item.why_rejected)
            ));
        }
        lines.push(format!(
            "Verification: {}",
            collapse_single_line(&self.verification)
        ));
        lines.join("\n")
    }

    pub fn embed_into_content(&self, base_content: &str) -> String {
        let prefix = base_content
            .split_once(DECISION_WHY_HEADER)
            .map_or(base_content, |(before, _)| before)
            .trim_end();
        let block = self.render_canonical_block();
        if prefix.is_empty() {
            block
        } else {
            format!("{prefix}\n\n{block}")
        }
    }

    pub fn rejected_tokens(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for item in &self.rejected_alternatives {
            let mut found_for_item = false;
            for tok in extract_backticked_tokens(&item.alternative) {
                found_for_item = true;
                if !out.iter().any(|(existing, _)| existing == &tok) {
                    out.push((tok, item.why_rejected.clone()));
                }
            }
            if !found_for_item
                && let Some(plain_tok) = extract_plain_code_alternative(&item.alternative)
                && !out.iter().any(|(existing, _)| existing == &plain_tok)
            {
                out.push((plain_tok, item.why_rejected.clone()));
            }
        }
        out
    }

    pub fn index_tags(&self) -> Vec<String> {
        let mut tags = vec![HAS_DECISION_WHY_TAG.to_string()];
        for (tok, _) in self.rejected_tokens() {
            let tag = format!("{REJECTED_ALT_TAG_PREFIX}{tok}");
            if !tags.contains(&tag) && tags.len() < 16 {
                tags.push(tag);
            }
        }
        tags
    }

    pub fn compact_guard_summary(&self) -> String {
        let rejected_str = self
            .rejected_alternatives
            .iter()
            .take(3)
            .map(|r| format!("{} (rejected: {})", r.alternative, r.why_rejected))
            .collect::<Vec<_>>()
            .join("; ");
        format!("Invariant: {} | Rejected: {rejected_str}", self.invariant)
    }

    /// Check whether `new_text` introduces a rejected code token that was NOT already
    /// present in executable code in `old_text`.
    /// Comments and string literals are stripped via [`strip_executable_code_only`] on
    /// **both** `old_text` and `new_text`, eliminating comment/string false positives AND
    /// closing the comment-to-code promotion security bypass.
    pub fn check_counterfactual_violation(
        &self,
        old_text: Option<&str>,
        new_text: &str,
    ) -> Option<(String, String)> {
        let lexed_new = strip_executable_code_only(new_text);
        if lexed_new.trim().is_empty() {
            return None;
        }
        let canon_new = canonicalize_code_spacing(&lexed_new);
        let untyped_new = canonicalize_code_untyped(&lexed_new);
        let lexed_old = old_text.map(strip_executable_code_only);
        let canon_old = lexed_old.as_deref().map(canonicalize_code_spacing);
        let untyped_old = lexed_old.as_deref().map(canonicalize_code_untyped);

        let matches_token = |raw_code: &str, canon_code: &str, untyped_code: &str, tok: &str| {
            if is_ident_only(tok) {
                contains_ident_bounded(raw_code, tok)
            } else {
                let canon_tok = canonicalize_code_spacing(tok);
                let untyped_tok = canonicalize_code_untyped(tok);
                raw_code.contains(tok)
                    || (!canon_tok.is_empty() && canon_code.contains(&canon_tok))
                    || (!untyped_tok.is_empty()
                        && untyped_tok.contains('=')
                        && untyped_code.contains(&untyped_tok))
            }
        };

        for (tok, why) in self.rejected_tokens() {
            let in_new = matches_token(&lexed_new, &canon_new, &untyped_new, &tok);
            let in_old = lexed_old
                .as_deref()
                .zip(canon_old.as_deref())
                .zip(untyped_old.as_deref())
                .is_some_and(|((ro, co), uo)| matches_token(ro, co, uo, &tok));
            if in_new && !in_old {
                return Some((tok, why));
            }
        }
        None
    }

    /// Shell-write counterfactual check (`sed -i '...'`, `python -c "..."`, heredocs, `tee`, `patch`):
    /// inspects the full command text INCLUDING text inside quotes because shell writers carry
    /// replacement code inside quoted arguments.
    pub fn check_counterfactual_violation_including_quotes(
        &self,
        old_file_text: Option<&str>,
        shell_cmd: &str,
    ) -> Option<(String, String)> {
        if shell_cmd.trim().is_empty() {
            return None;
        }
        let canon_new = canonicalize_code_spacing(shell_cmd);
        let untyped_new = canonicalize_code_untyped(shell_cmd);
        let lexed_old = old_file_text.map(strip_executable_code_only);
        let canon_old = lexed_old.as_deref().map(canonicalize_code_spacing);
        let untyped_old = lexed_old.as_deref().map(canonicalize_code_untyped);

        let matches_token = |raw_text: &str, canon_text: &str, untyped_text: &str, tok: &str| {
            if is_ident_only(tok) {
                contains_ident_bounded(raw_text, tok)
            } else {
                let canon_tok = canonicalize_code_spacing(tok);
                let untyped_tok = canonicalize_code_untyped(tok);
                raw_text.contains(tok)
                    || (!canon_tok.is_empty() && canon_text.contains(&canon_tok))
                    || (!untyped_tok.is_empty()
                        && untyped_tok.contains('=')
                        && untyped_text.contains(&untyped_tok))
            }
        };

        for (tok, why) in self.rejected_tokens() {
            let in_new = matches_token(shell_cmd, &canon_new, &untyped_new, &tok);
            let in_old = lexed_old
                .as_deref()
                .zip(canon_old.as_deref())
                .zip(untyped_old.as_deref())
                .is_some_and(|((ro, co), uo)| matches_token(ro, co, uo, &tok));
            if in_new && !in_old {
                return Some((tok, why));
            }
        }
        None
    }
}

pub(super) fn is_plain_code_like_token(tok: &str) -> bool {
    let t = tok.trim();
    if t.chars().count() < 2 {
        return false;
    }
    if t.starts_with("--")
        || t.contains('_')
        || t.contains("::")
        || t.contains("->")
        || t.contains("=>")
        || t.contains('/')
        || t.ends_with("()")
        || (t.contains('(') && t.ends_with(')'))
        || (t.contains('.') && !t.ends_with('.'))
    {
        return true;
    }
    // camelCase or PascalCase code identifier
    let has_upper = t.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = t.bytes().any(|b| b.is_ascii_lowercase());
    has_upper && has_lower && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn extract_plain_code_alternative(alt: &str) -> Option<String> {
    let trimmed = alt.trim();
    if trimmed.len() < 2 || trimmed.len() > 160 {
        return None;
    }
    // Assignment / declaration expression like `MAX_RETRIES = 5` or `port: 8080`
    if let Some((lhs, rhs)) = trimmed.split_once('=').or_else(|| trimmed.split_once(':')) {
        let lhs_t = lhs.trim();
        let rhs_t = rhs.trim();
        let lhs_word_count = lhs_t.split_whitespace().count();
        if (1..=2).contains(&lhs_word_count)
            && !lhs_t.is_empty()
            && !rhs_t.is_empty()
            && (is_plain_code_like_token(lhs_t)
                || rhs_t.bytes().any(|b| b.is_ascii_digit())
                || rhs_t.starts_with('"')
                || rhs_t.starts_with('\''))
        {
            return Some(trimmed.to_string());
        }
    }
    if !trimmed.contains(char::is_whitespace) && is_plain_code_like_token(trimmed) {
        return Some(trimmed.to_string());
    }
    None
}
