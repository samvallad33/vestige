//! Roget's Thesaurus of English Words and Phrases (1911 Public Domain Edition,
//! Project Gutenberg eBook #10681, whole and unedited).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};

const ROGET_BODY_BYTES: &[u8] = include_bytes!("../data/roget/10681-body.txt");

pub const ROGET_SHA256: &str = "6a01f0d889c77b278f72828597dc4bb8b1978b3a5c55f871f4ddff0160cede31";

// hardcode-scan: closed-class (Roget 1911 editorial POS abbreviations and English inflectional suffixes)
const ROGET_META_ABBREV: &[&str] = &[
    "adj", "adv", "phr", "int", "lat", "fr", "it", "gr", "sp", "ger", "contr", "obs", "arch",
    "colloq", "slang", "poet", "med", "law", "naut", "mil", "mus", "bot", "zool", "chem", "geom",
    "math", "etc", "vide", "see", "the", "and", "for", "with", "from", "into", "that", "this",
    "one", "not", "out", "off", "all", "have", "has", "had", "was", "were", "are", "been",
];

// hardcode-scan: closed-class (English inflectional morphology stripping for Roget headword lookup)
const ROGET_MORPH: &[(&str, &str)] = &[
    ("ies", "y"),
    ("ied", "y"),
    ("ing", ""),
    ("ing", "e"),
    ("ed", ""),
    ("ed", "e"),
    ("ly", ""),
    ("es", ""),
    ("s", ""),
];

#[derive(Default)]
struct RogetTable {
    semi_groups: Vec<Vec<String>>,
    heads: Vec<Vec<String>>,
    word_locs: HashMap<String, Vec<(u16, u32)>>,
    word_head_df: HashMap<String, u16>,
}

fn clean_roget_tokens(seg: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(seg.len());
    let (mut in_bracket, mut in_paren) = (false, false);
    for ch in seg.chars() {
        match ch {
            '[' => in_bracket = true,
            ']' => in_bracket = false,
            '(' => in_paren = true,
            ')' => in_paren = false,
            _ if !in_bracket && !in_paren => cleaned.push(ch),
            _ => cleaned.push(' '),
        }
    }
    let body = cleaned.split("&c").next().unwrap_or(&cleaned);
    let mut out = Vec::new();
    for raw in body.split(|c: char| !c.is_ascii_alphabetic()) {
        if (3..=24).contains(&raw.len()) {
            let w = raw.to_ascii_lowercase();
            if !ROGET_META_ABBREV.contains(&w.as_str()) && !out.contains(&w) {
                out.push(w);
            }
        }
    }
    out
}

impl RogetTable {
    fn flush_head(&mut self, buf: &str) {
        if buf.is_empty() {
            return;
        }
        let Ok(head_idx) = u16::try_from(self.heads.len()) else {
            return;
        };
        let mut head_words: Vec<String> = Vec::new();
        for semi_seg in buf.split([';', '.']) {
            let toks = clean_roget_tokens(semi_seg);
            if !(2..=48).contains(&toks.len()) {
                continue;
            }
            let Ok(sg_idx) = u32::try_from(self.semi_groups.len()) else {
                continue;
            };
            for w in &toks {
                if !head_words.contains(w) && head_words.len() < 160 {
                    head_words.push(w.clone());
                }
                let locs = self.word_locs.entry(w.clone()).or_default();
                if locs.len() < 32 {
                    locs.push((head_idx, sg_idx));
                }
            }
            self.semi_groups.push(toks);
        }
        for w in &head_words {
            *self.word_head_df.entry(w.clone()).or_insert(0) += 1;
        }
        self.heads.push(head_words);
    }
}

fn parse_roget() -> RogetTable {
    let mut tbl = RogetTable::default();
    let mut cur_head_buf = String::new();
    let mut in_entry = false;

    let roget_text = String::from_utf8_lossy(ROGET_BODY_BYTES);
    for line in roget_text.lines() {
        let trimmed = line.trim();
        let s = trimmed.trim_start_matches('#');
        let digits_end = s.bytes().take_while(u8::is_ascii_digit).count();
        let is_new_head = (1..=4).contains(&digits_end)
            && s.get(digits_end..)
                .is_some_and(|rest| rest.starts_with(". "))
            && trimmed.contains(" -- ");
        if is_new_head {
            if in_entry {
                tbl.flush_head(&cur_head_buf);
                cur_head_buf.clear();
            }
            in_entry = true;
            if let Some((head_part, rest)) = trimmed.split_once(" -- ") {
                if let Some((_, title)) = head_part.split_once(". ") {
                    cur_head_buf.push_str(title);
                    cur_head_buf.push(';');
                }
                cur_head_buf.push_str(rest);
                cur_head_buf.push(' ');
            }
        } else if in_entry {
            if trimmed.starts_with("End of the Project Gutenberg") {
                break;
            }
            if !trimmed.starts_with("Phr.") {
                cur_head_buf.push_str(trimmed);
                cur_head_buf.push(' ');
            }
        }
    }
    if in_entry {
        tbl.flush_head(&cur_head_buf);
    }
    tbl
}

fn table() -> &'static RogetTable {
    static T: OnceLock<RogetTable> = OnceLock::new();
    T.get_or_init(parse_roget)
}

type RogetCache = Mutex<HashMap<(String, usize), Vec<(&'static str, u16)>>>;

/// Return up to `max_out` deterministic conceptual neighbors `(lemma, weight_u16)` from Roget 1911.
pub fn conceptual_neighbors(word: &str, max_out: usize) -> Vec<(&'static str, u16)> {
    static CACHE: OnceLock<RogetCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (word.to_ascii_lowercase(), max_out);
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return hit.clone();
    }

    let tbl = table();
    let locs = tbl.word_locs.get(&key.0).map(Vec::as_slice).or_else(|| {
        ROGET_MORPH.iter().find_map(|&(suf, rep)| {
            let base = key.0.strip_suffix(suf)?;
            (base.len() >= 3)
                .then(|| {
                    tbl.word_locs
                        .get(&format!("{base}{rep}"))
                        .map(Vec::as_slice)
                })
                .flatten()
        })
    });
    let Some(locs) = locs else { return Vec::new() };

    let mut scores: BTreeMap<&'static str, u16> = BTreeMap::new();
    let mut seen_heads: Vec<u16> = Vec::new();

    for &(h_idx, sg_idx) in locs.iter().take(12) {
        if let Some(sg) = tbl
            .semi_groups
            .get(usize::try_from(sg_idx).unwrap_or(usize::MAX))
        {
            for cand in sg {
                if cand != &key.0 {
                    let hdf = tbl.word_head_df.get(cand).copied().unwrap_or(1);
                    if hdf <= 28 {
                        let w = if hdf <= 4 {
                            92
                        } else if hdf <= 10 {
                            80
                        } else {
                            66
                        };
                        let e = scores.entry(cand.as_str()).or_insert(0);
                        *e = (*e).max(w);
                    }
                }
            }
        }
        if !seen_heads.contains(&h_idx) && seen_heads.len() < 4 {
            seen_heads.push(h_idx);
            if let Some(hw) = tbl.heads.get(usize::from(h_idx)) {
                for cand in hw {
                    if cand != &key.0 {
                        let hdf = tbl.word_head_df.get(cand).copied().unwrap_or(1);
                        if hdf <= 12 {
                            let w = if (2..=8).contains(&hdf) {
                                64
                            } else if hdf == 1 {
                                52
                            } else {
                                46
                            };
                            let e = scores.entry(cand.as_str()).or_insert(0);
                            *e = (*e).max(w);
                        }
                    }
                }
            }
        }
    }

    let mut out: Vec<(&'static str, u16)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    out.truncate(max_out);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, out.clone());
    }
    out
}
