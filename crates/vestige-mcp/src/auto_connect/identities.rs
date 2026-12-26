use super::{
    BTreeMap, BTreeSet, DateTime, Holder, Identity, IdentityKind, RankedCandidate, SMALL_TAG_GROUP,
    SkipReason, SkippedTag, Utc, is_hub_tag, pairs_among, rank_candidates,
};

pub(super) fn rank_open(
    open: &[&Holder],
    in_play: &BTreeSet<&Identity>,
    carriers: &BTreeMap<Identity, usize>,
) -> Vec<RankedCandidate> {
    let mut ranked: Vec<RankedCandidate> = open
        .iter()
        .filter_map(|holder| {
            let shared: Vec<(Identity, usize)> = holder
                .identities
                .iter()
                .filter(|id| in_play.contains(id))
                .map(|id| (id.clone(), carriers.get(id).copied().unwrap_or(0)))
                .collect();
            (!shared.is_empty()).then(|| RankedCandidate {
                id: holder.id.clone(),
                shared,
            })
        })
        .collect();
    rank_candidates(&mut ranked);
    ranked
}

pub(super) fn pair_key(left: &str, right: &str) -> Option<(String, String)> {
    (left != right).then(|| {
        if left < right {
            (left.to_string(), right.to_string())
        } else {
            (right.to_string(), left.to_string())
        }
    })
}

pub(super) fn earlier_first(
    left: (&str, DateTime<Utc>),
    right: (&str, DateTime<Utc>),
) -> (String, String) {
    if left.1.cmp(&right.1).then_with(|| left.0.cmp(right.0)) == std::cmp::Ordering::Less {
        (left.0.to_string(), right.0.to_string())
    } else {
        (right.0.to_string(), left.0.to_string())
    }
}

pub fn scan_skipped_tags<'a>(
    tag_lists: impl IntoIterator<Item = &'a [String]>,
    max_edges: usize,
) -> Vec<SkippedTag> {
    let mut scope_size = 0usize;
    let mut carriers: BTreeMap<&'a str, usize> = BTreeMap::new();
    for tags in tag_lists {
        scope_size += 1;
        let distinct: BTreeSet<&'a str> = tags.iter().map(String::as_str).collect();
        for tag in distinct {
            *carriers.entry(tag).or_insert(0) += 1;
        }
    }
    carriers
        .into_iter()
        .filter(|(_, count)| *count > SMALL_TAG_GROUP)
        .filter_map(|(tag, count)| {
            let reason = if is_hub_tag(count, scope_size) {
                SkipReason::Hub
            } else if pairs_among(count) > max_edges {
                SkipReason::OverScanBudget {
                    pairs: pairs_among(count),
                    max_edges,
                }
            } else {
                return None;
            };
            Some(SkippedTag {
                tag: tag.to_string(),
                carriers: count,
                scope_size,
                reason,
            })
        })
        .collect()
}

pub fn joining_identities(
    left: &BTreeSet<Identity>,
    right: &BTreeSet<Identity>,
    common_tags: &BTreeMap<String, usize>,
) -> Vec<Identity> {
    left.intersection(right)
        .filter(|id| id.kind != IdentityKind::Tag || !common_tags.contains_key(&id.value))
        .cloned()
        .collect()
}

pub fn distinct_values(identities: &[Identity]) -> usize {
    identities
        .iter()
        .map(|id| id.value.as_str())
        .collect::<BTreeSet<_>>()
        .len()
}

pub fn extract_identities(content: &str, tags: &[String]) -> Vec<Identity> {
    let mut identities: BTreeSet<Identity> = BTreeSet::new();
    for tag in tags {
        if tag.is_empty() || tag == "has:research-why" || tag == "has:decision-why" {
            continue;
        }
        identities.insert(Identity::new(IdentityKind::Tag, tag.clone()));
        identities.extend(classify_token(tag));
    }
    let mut previous: Option<&str> = None;
    for token in content.split_whitespace() {
        let found = classify_token(token);
        if previous.is_some_and(names_a_session) {
            identities.extend(
                found
                    .into_iter()
                    .filter(|id| id.kind != IdentityKind::Commit),
            );
        } else {
            identities.extend(found);
        }
        previous = Some(token);
    }
    identities.into_iter().collect()
}

pub(super) fn names_a_session(token: &str) -> bool {
    let word = token
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([':', '=', ',']);
    ["session", "session_id", "session-id", "sessionid"]
        .iter()
        .any(|name| word.eq_ignore_ascii_case(name))
}

pub(super) fn may_be_identity(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.iter().any(|b| matches!(b, b'.' | b'#' | b':'))
        || bytes.iter().filter(|b| b.is_ascii_hexdigit()).count() >= 7
}

pub(super) fn classify_token(raw: &str) -> Vec<Identity> {
    if !may_be_identity(raw) {
        return Vec::new();
    }
    let token = raw
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([
            '"', '\'', '`', ')', ']', '}', '>', ',', ';', '!', '?', '.', ':',
        ]);
    if token.is_empty() {
        return Vec::new();
    }

    for scheme in ["https://", "http://"] {
        if let Some(rest) = token.strip_prefix(scheme) {
            if rest.is_empty() {
                return Vec::new();
            }
            let mut found = vec![Identity::new(IdentityKind::Url, token)];
            if let Some(issue) = github_issue_from_url(rest) {
                found.push(Identity::new(IdentityKind::Issue, issue));
            }
            return found;
        }
    }

    if is_issue_ref(token) {
        return vec![Identity::new(IdentityKind::Issue, token)];
    }
    if is_commit_sha(token) {
        return vec![Identity::new(
            IdentityKind::Commit,
            token.to_ascii_lowercase(),
        )];
    }

    let mut path = token;
    for _ in 0..2 {
        if let Some((head, tail)) = path.rsplit_once(':')
            && !tail.is_empty()
            && tail.bytes().all(|b| b.is_ascii_digit())
        {
            path = head;
        }
    }
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    if is_file_path(path) {
        return vec![Identity::new(IdentityKind::Path, path)];
    }
    Vec::new()
}

pub(super) fn is_issue_ref(token: &str) -> bool {
    let Some((repo_path, number)) = token.split_once('#') else {
        return false;
    };
    let Some((owner, repo)) = repo_path.split_once('/') else {
        return false;
    };
    is_github_owner(owner)
        && is_github_repo(repo)
        && !number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
}

pub(super) fn is_github_owner(owner: &str) -> bool {
    !owner.is_empty()
        && owner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub(super) fn is_github_repo(repo: &str) -> bool {
    !repo.is_empty()
        && repo
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(super) fn github_issue_from_url(rest: &str) -> Option<String> {
    let rest = rest.strip_prefix("github.com/")?;
    let mut parts = rest.splitn(4, '/');
    let (owner, repo, kind, tail) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if !is_github_owner(owner) || !is_github_repo(repo) || !matches!(kind, "issues" | "pull") {
        return None;
    }
    let digits = tail
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(tail.len());
    let (number, after) = tail.split_at(digits);
    (!number.is_empty() && (after.is_empty() || after.starts_with(['/', '#', '?'])))
        .then(|| format!("{owner}/{repo}#{number}"))
}

pub(super) fn is_commit_sha(token: &str) -> bool {
    if !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    match token.len() {
        40 => true,
        7..=39 => {
            token.bytes().any(|b| b.is_ascii_digit())
                && token.bytes().any(|b| b.is_ascii_alphabetic())
        }
        _ => false,
    }
}

pub(super) fn is_file_path(token: &str) -> bool {
    if token.is_empty()
        || !token.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'+' | b'@' | b'~' | b'-')
        })
    {
        return false;
    }
    let has_separator = token.contains('/');
    let mut segments = token.split('/');
    if token.starts_with('/') {
        segments.next();
    }
    let mut last = "";
    for segment in segments {
        if segment.is_empty() {
            return false;
        }
        last = segment;
    }
    let Some((stem, ext)) = last.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty()
        || ext.is_empty()
        || ext.len() > 10
        || !ext.bytes().all(|b| b.is_ascii_alphanumeric())
        || !ext.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return false;
    }
    if has_separator {
        return true;
    }
    stem.len() >= 2
        && stem.bytes().any(|b| b.is_ascii_alphabetic())
        && !is_version_shaped(stem)
        && (ext.len() >= 2 || ext.bytes().all(|b| b.is_ascii_lowercase()))
}

pub(super) fn is_version_shaped(stem: &str) -> bool {
    let digits = stem.strip_prefix(['v', 'V']).unwrap_or(stem);
    !digits.is_empty()
        && digits
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}
