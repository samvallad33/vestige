use super::{
    Duration, HashMap, Intention, IntentionSource, IntentionTrigger, Priority,
    ProspectiveMemoryError, RecurrencePattern, Result, TriggerPattern, Utc,
};

/// Natural-language parser for simple reminder/intention expressions.
pub struct IntentionParser {
    pub(super) time_keywords: HashMap<String, Duration>,
}

impl Default for IntentionParser {
    fn default() -> Self {
        Self::new()
    }
}

impl IntentionParser {
    pub fn new() -> Self {
        let time_keywords = [
            ("in a minute", Duration::minutes(1)),
            ("in 5 minutes", Duration::minutes(5)),
            ("in 10 minutes", Duration::minutes(10)),
            ("in 15 minutes", Duration::minutes(15)),
            ("in 30 minutes", Duration::minutes(30)),
            ("in an hour", Duration::hours(1)),
            ("in 2 hours", Duration::hours(2)),
            ("tomorrow", Duration::hours(24)),
            ("next week", Duration::days(7)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        Self { time_keywords }
    }

    pub fn parse(&self, text: &str) -> Result<Intention> {
        let text_lower = text.to_lowercase();
        let (trigger, content) = self.extract_trigger_and_content(&text_lower, text, 0)?;
        let mut intention = Intention::new(content, trigger);
        intention.source = IntentionSource::NaturalLanguage {
            original_text: text.to_string(),
            confidence: 0.7,
        };
        if ["urgent", "important", "critical", "asap"]
            .iter()
            .any(|kw| text_lower.contains(kw))
        {
            intention.priority = Priority::High;
        }
        Ok(intention)
    }

    pub(super) fn extract_trigger_and_content(
        &self,
        text_lower: &str,
        original: &str,
        depth: usize,
    ) -> Result<(IntentionTrigger, String)> {
        if depth >= 5 {
            return Err(ProspectiveMemoryError::ParseError(
                "Recurrence nesting exceeds five levels".into(),
            ));
        }

        if let Some((recurrence, interval, start, end)) = Self::parse_recurrence(original) {
            let without_recurrence = format!(
                "{}{}",
                original.get(..start).unwrap_or(""),
                original.get(end..).unwrap_or("")
            );
            let cleaned = Self::clean_intention_content(&without_recurrence);
            let next = Utc::now().checked_add_signed(interval).ok_or_else(|| {
                ProspectiveMemoryError::ParseError("Recurrence exceeds timestamp range".into())
            })?;
            let base = self
                .extract_trigger_and_content(
                    &without_recurrence.to_lowercase(),
                    &without_recurrence,
                    depth + 1,
                )
                .map(|(trigger, _)| trigger)
                .or_else(|error| {
                    if Self::parse_recurrence(&without_recurrence).is_some() {
                        Err(error)
                    } else {
                        Ok(IntentionTrigger::TimeBased { at: next })
                    }
                })?;
            return Ok((
                IntentionTrigger::Recurring {
                    base: Box::new(base),
                    recurrence,
                    next_occurrence: Some(next),
                },
                cleaned,
            ));
        }

        if let Some(when_byte_idx) = text_lower.find(" when ") {
            let when_char_idx = text_lower
                .get(..when_byte_idx)
                .map_or(0, |s| s.chars().count());
            let skip_len = if text_lower.starts_with("remind me to ") {
                13
            } else if text_lower.starts_with("remind me ") {
                10
            } else {
                0
            };
            let content_part: String = original
                .chars()
                .skip(skip_len)
                .take(when_char_idx.saturating_sub(skip_len))
                .collect();
            let condition_part: String = original.chars().skip(when_char_idx + 6).collect();
            return Ok((
                IntentionTrigger::EventBased {
                    condition: condition_part.clone(),
                    pattern: TriggerPattern::exact(&condition_part),
                },
                content_part,
            ));
        }

        for (keyword, duration) in &self.time_keywords {
            if text_lower.contains(keyword) {
                return Ok((
                    IntentionTrigger::after_duration(*duration),
                    Self::extract_content(original, keyword),
                ));
            }
        }

        let at_idx = original
            .as_bytes()
            .windows(4)
            .position(|w| matches!(w, [b' ', b'a' | b'A', b't' | b'T', b' ']));
        if let Some(idx) = at_idx
            && let Some(part0) = original.get(..idx)
        {
            let part0_lower = part0.to_lowercase();
            let skip_len = if part0_lower.starts_with("remind me to ") {
                13
            } else if part0_lower.starts_with("remind me ") {
                10
            } else {
                0
            };
            let content: String = part0.chars().skip(skip_len).collect();
            return Ok((
                IntentionTrigger::after_duration(Duration::hours(1)),
                content,
            ));
        }

        for (prefix, char_len) in [
            ("i should ", 9),
            ("i need to ", 10),
            ("don't forget to ", 16),
            ("remember to ", 12),
        ] {
            if text_lower.starts_with(prefix) {
                let content: String = original.chars().skip(char_len).collect();
                if let Some(entity) = Self::extract_entity(text_lower) {
                    return Ok((
                        IntentionTrigger::EventBased {
                            condition: format!("Meeting or conversation with {entity}"),
                            pattern: TriggerPattern::exact(&entity),
                        },
                        content,
                    ));
                }
                return Ok((
                    IntentionTrigger::after_duration(Duration::hours(1)),
                    content,
                ));
            }
        }

        Err(ProspectiveMemoryError::ParseError(
            "Could not parse intention from text".to_string(),
        ))
    }

    pub(super) fn parse_recurrence(
        original: &str,
    ) -> Option<(RecurrencePattern, Duration, usize, usize)> {
        let lower = original.to_ascii_lowercase();
        for (phrase, minutes) in [
            ("every fortnight", 20_160_i64),
            ("fortnightly", 20_160_i64),
            ("every two weeks", 20_160_i64),
            ("every other week", 20_160_i64),
            ("every 2 weeks", 20_160_i64),
            ("every week", 10_080_i64),
            ("weekly", 10_080_i64),
            ("every day", 1_440_i64),
            ("daily", 1_440_i64),
            ("every hour", 60_i64),
            ("hourly", 60_i64),
        ] {
            if let Some(start) = lower.find(phrase) {
                return Some((
                    RecurrencePattern::EveryMinutes(minutes),
                    Duration::minutes(minutes),
                    start,
                    start + phrase.len(),
                ));
            }
        }

        let mut search_from = 0;
        while let Some(relative) = lower.get(search_from..).and_then(|s| s.find("every ")) {
            let start = search_from + relative;
            let number_start = start + "every ".len();
            let Some(tail) = lower.get(number_start..) else {
                break;
            };
            let digit_count = tail.bytes().take_while(u8::is_ascii_digit).count();
            if digit_count == 0 {
                search_from = number_start;
                continue;
            }
            let amount = tail.get(..digit_count)?.parse::<i64>().ok()?;
            if amount <= 0 {
                return None;
            }
            let unit_start = number_start + digit_count;
            let raw_unit = lower.get(unit_start..)?;
            let unit_tail = raw_unit.trim_start();
            let whitespace = raw_unit.len() - unit_tail.len();

            let matched_unit = [
                ("minutes", 1_i64),
                ("minute", 1),
                ("hours", 60),
                ("hour", 60),
                ("days", 1_440),
                ("day", 1_440),
                ("weeks", 10_080),
                ("week", 10_080),
                ("fortnights", 20_160),
                ("fortnight", 20_160),
            ]
            .into_iter()
            .find(|(unit, _)| unit_tail.starts_with(unit));

            let Some((unit_str, mult)) = matched_unit else {
                search_from = number_start;
                continue;
            };
            let minutes = amount.checked_mul(mult)?;
            if !(1..=5_256_000).contains(&minutes) {
                return None;
            }
            let interval = Duration::try_minutes(minutes)?;
            let end = unit_start + whitespace + unit_str.len();
            return Some((
                RecurrencePattern::EveryMinutes(minutes),
                interval,
                start,
                end,
            ));
        }
        None
    }

    pub(super) fn clean_intention_content(text: &str) -> String {
        let mut cleaned = text.trim().to_string();
        let lower = cleaned.to_ascii_lowercase();
        for prefix in ["remind me to ", "remind me ", "remember to "] {
            if lower.starts_with(prefix) {
                cleaned = cleaned.get(prefix.len()..).unwrap_or("").trim().to_string();
                break;
            }
        }
        cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    pub(super) fn extract_content(original: &str, keyword: &str) -> String {
        original
            .replace(keyword, "")
            .replace(&keyword.to_uppercase(), "")
            .replace("remind me to ", "")
            .replace("Remind me to ", "")
            .replace("remind me ", "")
            .replace("Remind me ", "")
            .trim()
            .to_string()
    }

    pub(super) fn extract_entity(text_lower: &str) -> Option<String> {
        for pattern in ["tell ", "ask ", "with ", "to "] {
            if let Some(idx) = text_lower.find(pattern)
                && let Some(after) = text_lower.get(idx + pattern.len()..)
                && let Some((entity, _)) = after.split_once(' ')
                && !matches!(entity, "the" | "a" | "an" | "about" | "to" | "for")
            {
                return Some(entity.to_string());
            }
        }
        None
    }
}
