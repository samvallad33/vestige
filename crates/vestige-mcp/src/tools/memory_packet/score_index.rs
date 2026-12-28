use super::{
    BTreeSet, Datelike, Days, HashMapExt, KnowledgeNode, MONTHS, NaiveDate, RapidHashMap, Storage,
    Utc, Value, Weekday, for_each_day_key,
};

pub(crate) fn scores_from_receipts(receipts: &[Value]) -> RapidHashMap<String, i128> {
    let mut scores = RapidHashMap::with_capacity(receipts.len());
    for row in receipts {
        if let (Some(id), Some(old), Some(new)) = (
            row.get("memory_id").and_then(Value::as_str),
            row.get("old_stability_q").and_then(Value::as_i64),
            row.get("new_stability_q").and_then(Value::as_i64),
        ) {
            *scores.entry(id.to_owned()).or_default() += i128::from(new) - i128::from(old);
        }
    }
    scores
}

pub(crate) fn scores(storage: &Storage) -> RapidHashMap<String, i128> {
    scores_from_receipts(&storage.salience_receipts().unwrap_or_default())
}

pub(crate) fn compare(
    a: &KnowledgeNode,
    b: &KnowledgeNode,
    scores: &RapidHashMap<String, i128>,
) -> std::cmp::Ordering {
    scores
        .get(&b.id)
        .copied()
        .unwrap_or_default()
        .cmp(&scores.get(&a.id).copied().unwrap_or_default())
        .then_with(|| b.stability.total_cmp(&a.stability))
        .then_with(|| b.created_at.cmp(&a.created_at))
        .then_with(|| b.id.cmp(&a.id))
}

pub(super) fn thing_words(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let w = w.to_lowercase();
            let n = w.chars().count();
            if n > 4
                && let Some(stem) = w.strip_suffix("ies")
            {
                format!("{stem}y")
            } else if n > 4
                && let Some(stem) = w.strip_suffix("oes")
            {
                format!("{stem}o")
            } else if n > 3
                && !w.ends_with("ss")
                && !w.ends_with("us")
                && let Some(stem) = w.strip_suffix('s')
            {
                stem.to_string()
            } else {
                w
            }
        })
        .collect()
}

pub(super) fn thing_keys(raw: &str) -> BTreeSet<String> {
    let words = thing_words(raw);
    let mut keys = BTreeSet::new();
    for len in 1..=3 {
        for run in words.windows(len) {
            let key = run.join("-");
            if key.chars().count() >= 3 {
                keys.insert(key);
            }
        }
    }
    keys
}

pub(super) fn parse_iso_or_slash_date(word: &str) -> Option<NaiveDate> {
    let sep = if word.contains('-') { '-' } else { '/' };
    let parts: Vec<&str> = word.split(sep).collect();
    let [y, m, d] = parts.as_slice() else {
        return None;
    };
    if y.len() != 4
        || m.len() != 2
        || d.len() != 2
        || ![y, m, d]
            .iter()
            .all(|s| s.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    NaiveDate::from_ymd_opt(y.parse().ok()?, m.parse().ok()?, d.parse().ok()?)
}

pub(super) fn insert_date_keys(tags: &mut BTreeSet<String>, date: NaiveDate) {
    let (y, m, d) = (date.year(), date.month(), date.day());
    tags.insert(format!("day:{y:04}-{m:02}-{d:02}"));
    tags.insert(format!("date:{y:04}-{m:02}-{d:02}"));
    tags.insert(format!("date:{y:04}/{m:02}/{d:02}"));
    tags.insert(format!("yearly:{m:02}-{d:02}"));
}

pub(super) fn insert_day_window(tags: &mut BTreeSet<String>, center: NaiveDate, tol: u64) {
    for delta in 0..=tol {
        if let Some(d) = center.checked_sub_days(Days::new(delta)) {
            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
        }
        if let Some(d) = center.checked_add_days(Days::new(delta)) {
            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
        }
    }
}

pub(super) fn word_number(token: &str) -> Option<u64> {
    if let Ok(n) = token.parse::<u64>() {
        return (1..=365).contains(&n).then_some(n);
    }
    match token {
        "a" | "an" | "one" => Some(1),
        "couple" | "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

pub(super) fn parse_weekday(token: &str) -> Option<Weekday> {
    match token {
        "monday" => Some(Weekday::Mon),
        "tuesday" => Some(Weekday::Tue),
        "wednesday" => Some(Weekday::Wed),
        "thursday" => Some(Weekday::Thu),
        "friday" => Some(Weekday::Fri),
        "saturday" => Some(Weekday::Sat),
        "sunday" => Some(Weekday::Sun),
        _ => None,
    }
}

pub(super) fn content_matches_day_hit(content: &str, hits: &BTreeSet<String>) -> bool {
    let mut matched = false;
    for_each_day_key(content, |key| {
        if hits.contains(&key) {
            matched = true;
        }
    });
    matched
}

pub(super) fn joins_index(
    node: &KnowledgeNode,
    hits: &BTreeSet<String>,
    has_day_hits: bool,
) -> bool {
    !hits.is_empty()
        && (node.tags.iter().any(|tag| {
            hits.contains(tag)
                || (has_day_hits
                    && (tag.starts_with("date:") || tag.starts_with("day:"))
                    && content_matches_day_hit(tag, hits))
        }) || (has_day_hits && content_matches_day_hit(&node.content, hits)))
}

pub(crate) fn index_tags(prompt: &str) -> BTreeSet<String> {
    let mut tags: BTreeSet<String> = thing_keys(prompt)
        .into_iter()
        .map(|k| format!("avoid:{k}"))
        .collect();
    let lower = prompt.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '/'))
        .filter(|w| !w.is_empty())
        .collect();
    let mut explicit_dates = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if let Some(date) = parse_iso_or_slash_date(word) {
            insert_date_keys(&mut tags, date);
            explicit_dates.push(date);
        }
        if let Some(month) = MONTHS.iter().position(|name| name == word)
            && let Some(day @ 1..=31) = words.get(i + 1).map(|w| {
                w.trim_end_matches(char::is_alphabetic)
                    .parse::<u32>()
                    .unwrap_or(0)
            })
        {
            tags.insert(format!("yearly:{:02}-{day:02}", month + 1));
        }
    }

    let asks_how_long_ago = words.windows(4).any(|w| {
        matches!(
            w,
            [
                "how",
                "many" | "long",
                "day" | "days" | "week" | "weeks" | "month" | "months" | "year" | "years",
                "ago" | "passed" | "have" | "had"
            ]
        )
    });
    if !asks_how_long_ago {
        let anchor = explicit_dates
            .first()
            .copied()
            .unwrap_or_else(|| Utc::now().date_naive());
        for (i, word) in words.iter().enumerate() {
            if *word == "yesterday"
                && let Some(d) = anchor.checked_sub_days(Days::new(1))
            {
                tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
            }
            if *word == "ago"
                && i >= 2
                && let Some(&unit) = words.get(i - 1)
            {
                let raw_n = if i >= 4
                    && words.get(i - 3).copied() == Some("couple")
                    && words.get(i - 2).copied() == Some("of")
                {
                    Some(2)
                } else {
                    words.get(i - 2).and_then(|w| word_number(w))
                };
                if let Some(n) = raw_n {
                    let center_tol = if unit.starts_with("day") {
                        Some((n, 1u64))
                    } else if unit.starts_with("week") {
                        Some((7 * n, 3u64))
                    } else if unit.starts_with("month") {
                        Some((30 * n, 5u64))
                    } else {
                        None
                    };
                    if let Some((days_back, tol)) = center_tol
                        && let Some(center) = anchor.checked_sub_days(Days::new(days_back))
                    {
                        insert_day_window(&mut tags, center, tol);
                    }
                }
            }
            if matches!(*word, "last" | "past" | "previous")
                && let Some(&next) = words.get(i + 1)
            {
                if let Some(target_wd) = parse_weekday(next) {
                    let cur = anchor.weekday().num_days_from_monday();
                    let tgt = target_wd.num_days_from_monday();
                    let diff = match (cur + 7 - tgt) % 7 {
                        0 => 7,
                        d => d,
                    };
                    if let Some(center) = anchor.checked_sub_days(Days::new(u64::from(diff))) {
                        insert_day_window(&mut tags, center, 1);
                    }
                } else if next == "weekend" {
                    for back in 1..=7u64 {
                        if let Some(d) = anchor.checked_sub_days(Days::new(back))
                            && matches!(d.weekday(), Weekday::Sat | Weekday::Sun)
                        {
                            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
                        }
                    }
                }
            }
        }
    }
    tags
}
