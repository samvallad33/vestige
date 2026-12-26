use super::{HashMap, NOUN_DETACH, Tables, push_unique, slice_of};

pub(super) fn norm_noun(w: &str, senses_map: &HashMap<String, Vec<u32>>) -> Option<String> {
    if w.len() < 3 || !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    if senses_map.contains_key(w) {
        return Some(w.to_string());
    }
    for (suf, rep) in NOUN_DETACH {
        if let Some(base) = w.strip_suffix(suf)
            && !base.is_empty()
        {
            let cand = format!("{base}{rep}");
            if cand.len() >= 3 && senses_map.contains_key(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

pub(super) fn record_neg_seg(
    seg: &[&str],
    syn: u32,
    senses: &HashMap<String, Vec<u32>>,
    phrase_senses: &HashMap<String, Vec<u32>>,
    syn_excludes: &mut HashMap<u32, Vec<String>>,
) {
    if seg.is_empty() {
        return;
    }
    if let Some(first_n) = seg.iter().find_map(|t| norm_noun(t, senses)) {
        push_unique(syn_excludes.entry(syn).or_default(), first_n);
    }
    if seg.len() >= 2 {
        let ph = seg.join(" ");
        if phrase_senses.contains_key(&ph) {
            push_unique(syn_excludes.entry(syn).or_default(), ph);
        } else if let Some(s_last) = seg.last().and_then(|t| norm_noun(t, senses)) {
            let prefix = seg.get(..seg.len().saturating_sub(1)).unwrap_or(&[]);
            let ph_sing = format!("{} {s_last}", prefix.join(" "));
            if phrase_senses.contains_key(&ph_sing) {
                push_unique(syn_excludes.entry(syn).or_default(), ph_sing);
            }
        }
    }
}

pub(super) fn parse(data: &str) -> Tables {
    let mut out = Tables::default();
    let mut raw_gloss: Vec<(u32, Vec<String>)> = Vec::new();
    let mut raw_def_text: Vec<(u32, String)> = Vec::new();
    let mut raw_compounds: Vec<(u32, Vec<String>)> = Vec::new();
    let mut cardinal_deg: Vec<(String, u16)> = Vec::new();

    for line in data.lines() {
        if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            continue;
        }
        let (head, gloss) = line.split_once(" | ").unwrap_or((line, ""));
        let f: Vec<&str> = head.split_ascii_whitespace().collect();
        let Some(own) = f.first().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let syn_lf = f.get(1).and_then(|s| s.parse::<u8>().ok());
        if let Some(lf) = syn_lf
            && lf < 64
        {
            out.synset_lex_filenum.insert(own, lf);
        }
        let Some(w_cnt) = f.get(3).and_then(|s| usize::from_str_radix(s, 16).ok()) else {
            continue;
        };
        let p_at = 4 + 2 * w_cnt;
        let Some(p_cnt) = f.get(p_at).and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        let mut is_instance_syn = false;
        for k in 0..p_cnt {
            let b = p_at + 1 + 4 * k;
            let (Some(&sym), Some(off), Some(&pos)) = (f.get(b), f.get(b + 1), f.get(b + 2)) else {
                break;
            };
            if pos != "n" {
                continue;
            }
            let Ok(o) = off.parse::<u32>() else { continue };
            match sym {
                "@" | "@i" => {
                    is_instance_syn |= sym == "@i";
                    push_unique(out.parents.entry(own).or_default(), o);
                    push_unique(out.children.entry(o).or_default(), own);
                }
                "#p" | "#m" => {
                    push_unique(out.holonyms.entry(own).or_default(), o);
                    push_unique(out.meronyms.entry(o).or_default(), own);
                }
                "%p" | "%m" | "~i" => push_unique(out.meronyms.entry(own).or_default(), o),
                "!" => {
                    push_unique(out.antonyms.entry(own).or_default(), o);
                    push_unique(out.antonyms.entry(o).or_default(), own);
                }
                ";c" => {
                    push_unique(out.topic_domains.entry(own).or_default(), o);
                }
                _ => {}
            }
        }
        for i in 0..w_cnt {
            let Some(lemma) = f.get(4 + 2 * i) else { break };
            if lemma.contains('_') {
                let all_parts: Vec<String> = lemma
                    .split('_')
                    .map(|p| p.trim_matches('.').to_lowercase())
                    .filter(|p| !p.is_empty())
                    .collect();
                if (2..=5).contains(&all_parts.len())
                    && all_parts.iter().all(|p| {
                        p.bytes()
                            .all(|b| b.is_ascii_alphabetic() || b == b'\'' || b == b'-')
                    })
                {
                    let phrase_key = all_parts.join(" ");
                    push_unique(
                        out.phrase_senses.entry(phrase_key.clone()).or_default(),
                        own,
                    );
                    push_unique(out.phrases.entry(own).or_default(), phrase_key.clone());
                    if let Some(stripped) = phrase_key.strip_prefix("the ")
                        && stripped.len() >= 3
                    {
                        push_unique(
                            out.phrase_senses.entry(stripped.to_string()).or_default(),
                            own,
                        );
                    }
                    if is_instance_syn
                        && let Some(tail) = all_parts.last()
                        && tail.len() >= 4
                        && tail.bytes().all(|b| b.is_ascii_alphabetic())
                    {
                        let entry = out.instance_surnames.entry(tail.clone()).or_default();
                        if entry.len() < 4 {
                            push_unique(entry, own);
                        }
                    }
                }
                let parts: Vec<String> = all_parts
                    .into_iter()
                    .filter(|p| p.len() >= 3 && p.bytes().all(|b| b.is_ascii_alphabetic()))
                    .collect();
                if parts.len() >= 2 {
                    raw_compounds.push((own, parts));
                }
                continue;
            }
            let key = lemma.to_lowercase();
            if syn_lf == Some(15) && lemma.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
                out.proper_locations.insert(key.clone());
            } else if syn_lf != Some(15) && lemma.bytes().all(|b| !b.is_ascii_uppercase()) {
                out.lowercase_non_locations.insert(key.clone());
            }
            push_unique(out.senses.entry(key.clone()).or_default(), own);
            push_unique(out.lemmas.entry(own).or_default(), key);
        }
        if !gloss.is_empty() {
            if gloss.contains("cardinal compass point")
                && gloss.contains("degrees")
                && let Some(hw) = f.get(4)
                && !hw.contains('_')
                && let Some(deg) = gloss
                    .split(|c: char| !c.is_ascii_digit())
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<u16>().ok())
                    .find(|&d| d < 360)
            {
                cardinal_deg.push((hw.to_ascii_lowercase(), deg));
            }
            let def_only = gloss.split('"').next().unwrap_or(gloss);
            raw_def_text.push((own, def_only.to_ascii_lowercase()));
            let gtoks: Vec<String> = def_only
                .split(|c: char| !c.is_ascii_alphabetic())
                .map(str::to_ascii_lowercase)
                .filter(|w| w.len() >= 3)
                .collect();
            if !gtoks.is_empty() {
                raw_gloss.push((own, gtoks));
            }
        }
    }

    for (w_a, deg_a) in &cardinal_deg {
        let opp_deg = (*deg_a + 180) % 360;
        if let Some((w_b, _)) = cardinal_deg.iter().find(|(_, d)| *d == opp_deg) {
            out.cardinal_opposite.insert(w_a.clone(), w_b.clone());
        }
    }

    for (syn, parts) in raw_compounds {
        let mut partners: Vec<String> = out.lemmas.get(&syn).cloned().unwrap_or_default();
        for &h in slice_of(&out.parents, syn)
            .iter()
            .chain(slice_of(&out.holonyms, syn))
        {
            for x in slice_of(&out.lemmas, h) {
                push_unique(&mut partners, x.clone());
            }
        }
        for p in &parts {
            push_unique(&mut partners, p.clone());
        }
        for p in &parts {
            if out.senses.get(p).is_none_or(|s| s.len() <= 4) {
                let entry = out.compound_links.entry(p.clone()).or_default();
                for partner in &partners {
                    if partner != p && entry.len() < 16 {
                        push_unique(entry, partner.clone());
                    }
                }
            }
        }
    }

    let mut gloss_df: HashMap<String, u32> = HashMap::new();
    for (_syn, gtoks) in &raw_gloss {
        let mut uniq: Vec<String> = Vec::new();
        for tok in gtoks {
            let base = if out.senses.contains_key(tok) {
                tok.clone()
            } else if let Some(sing) = tok.strip_suffix('s')
                && sing.len() >= 3
                && out.senses.contains_key(sing)
            {
                sing.to_string()
            } else {
                continue;
            };
            push_unique(&mut uniq, base);
        }
        for u in uniq {
            *gloss_df.entry(u).or_insert(0) += 1;
        }
    }

    for (syn, gtoks) in raw_gloss {
        let mut kept: Vec<String> = Vec::new();
        for tok in gtoks {
            let low_poly = |w: &str| {
                out.senses
                    .get(w)
                    .is_some_and(|s| !s.is_empty() && s.len() <= 5)
            };
            let candidate = if low_poly(&tok) {
                Some(tok)
            } else if let Some(sing) = tok.strip_suffix('s')
                && sing.len() >= 3
                && low_poly(sing)
            {
                Some(sing.to_string())
            } else {
                None
            };
            if let Some(clean_tok) = candidate {
                let gdf = gloss_df.get(&clean_tok).copied().unwrap_or(0);
                let max_gdf = if clean_tok.len() >= 4 { 520 } else { 200 };
                if gdf <= max_gdf {
                    push_unique(&mut kept, clean_tok);
                    if kept.len() >= 16 {
                        break;
                    }
                }
            }
        }
        if !kept.is_empty() {
            let mut mono_targets: Vec<String> = Vec::new();
            for l in slice_of(&out.lemmas, syn) {
                if out.senses.get(l).is_some_and(|s| s.len() == 1) {
                    push_unique(&mut mono_targets, l.clone());
                }
            }
            if let Some(kids) = out.children.get(&syn)
                && kids.len() <= 4
            {
                for &ch in kids {
                    for cl in slice_of(&out.lemmas, ch) {
                        if out.senses.get(cl).is_some_and(|s| s.len() == 1) {
                            push_unique(&mut mono_targets, cl.clone());
                        }
                    }
                }
            }
            if !mono_targets.is_empty() {
                for gtok in &kept {
                    if gloss_df.get(gtok).copied().unwrap_or(0) <= 200 {
                        let entry = out.compound_links.entry(gtok.clone()).or_default();
                        for mt in &mono_targets {
                            if mt != gtok && entry.len() < 256 {
                                push_unique(entry, mt.clone());
                            }
                        }
                    }
                }
            }
            for gtok in &kept {
                if gloss_df.get(gtok).copied().unwrap_or(0) <= 140 {
                    let entry = out.gloss_to_synsets.entry(gtok.clone()).or_default();
                    if entry.len() < 48 {
                        push_unique(entry, syn);
                    }
                }
            }
            out.gloss_lemmas.insert(syn, kept);
        }
    }

    let mut syn_excludes: HashMap<u32, Vec<String>> = HashMap::new();
    let mut syn_has_part: HashMap<u32, Vec<String>> = HashMap::new();

    for &(syn, ref def_low) in &raw_def_text {
        for &m in slice_of(&out.meronyms, syn) {
            for ml in slice_of(&out.lemmas, m)
                .iter()
                .chain(slice_of(&out.phrases, m))
            {
                push_unique(syn_has_part.entry(syn).or_default(), ml.clone());
            }
        }

        for clause in def_low.split([';', '.']) {
            let mut cleaned = String::with_capacity(clause.len());
            let mut depth = 0usize;
            for ch in clause.chars() {
                match ch {
                    '(' => {
                        depth += 1;
                        cleaned.push(' ');
                    }
                    ')' => {
                        depth = depth.saturating_sub(1);
                        cleaned.push(' ');
                    }
                    _ if depth == 0 => {
                        cleaned.push(if ch.is_ascii_alphabetic() || ch == '-' {
                            ch
                        } else {
                            ' '
                        });
                    }
                    _ => {}
                }
            }
            let words: Vec<&str> = cleaned.split_ascii_whitespace().collect();

            for (idx, &tok) in words.iter().enumerate() {
                let neg_start = if tok == "no" || tok == "without" {
                    Some(idx + 1)
                } else if (tok == "inability" || tok == "unable")
                    && words.get(idx + 1) == Some(&"to")
                    && idx + 3 < words.len()
                {
                    Some(idx + 3)
                } else {
                    None
                };
                if let Some(st) = neg_start {
                    let mut seg: Vec<&str> = Vec::new();
                    for &w in words.iter().skip(st).take(10) {
                        if matches!(w, "or" | "and" | "nor") {
                            record_neg_seg(
                                &seg,
                                syn,
                                &out.senses,
                                &out.phrase_senses,
                                &mut syn_excludes,
                            );
                            seg.clear();
                            continue;
                        }
                        if matches!(
                            w,
                            "at" | "in"
                                | "on"
                                | "from"
                                | "with"
                                | "for"
                                | "by"
                                | "to"
                                | "of"
                                | "that"
                                | "which"
                                | "who"
                        ) {
                            break;
                        }
                        if matches!(w, "any" | "all" | "other" | "a" | "an" | "the") {
                            continue;
                        }
                        seg.push(w);
                    }
                    record_neg_seg(
                        &seg,
                        syn,
                        &out.senses,
                        &out.phrase_senses,
                        &mut syn_excludes,
                    );
                }

                let comp_start = if ((tok == "parts" || tok == "consisting" || tok == "composed")
                    && words.get(idx + 1) == Some(&"of"))
                    || (tok == "made"
                        && words
                            .get(idx + 1)
                            .is_some_and(|w| matches!(*w, "of" | "from" | "with")))
                {
                    Some(idx + 2)
                } else {
                    None
                };
                if let Some(st) = comp_start {
                    let mut seg: Vec<&str> = Vec::new();
                    for &w in words.iter().skip(st).take(8) {
                        if matches!(w, "and" | "or") {
                            if let Some(head_n) = seg.last().and_then(|t| norm_noun(t, &out.senses))
                            {
                                push_unique(syn_has_part.entry(syn).or_default(), head_n);
                            }
                            seg.clear();
                            continue;
                        }
                        if matches!(
                            w,
                            "with"
                                | "in"
                                | "on"
                                | "for"
                                | "to"
                                | "by"
                                | "topped"
                                | "served"
                                | "cooked"
                                | "baked"
                                | "fried"
                        ) {
                            break;
                        }
                        if matches!(w, "a" | "an" | "the" | "equal") {
                            continue;
                        }
                        seg.push(w);
                    }
                    if let Some(head_n) = seg.last().and_then(|t| norm_noun(t, &out.senses)) {
                        push_unique(syn_has_part.entry(syn).or_default(), head_n);
                    }
                }
            }

            if let (Some(&w0), Some(&w1)) = (words.first(), words.get(1)) {
                if (w0.ends_with("en") || w0.ends_with("ed"))
                    && w0.len() >= 5
                    && let Some(n1) = norm_noun(w1, &out.senses)
                {
                    push_unique(syn_has_part.entry(syn).or_default(), n1);
                } else if w1 == "reproductive"
                    && let Some(n0) = norm_noun(w0, &out.senses)
                {
                    push_unique(syn_has_part.entry(syn).or_default(), n0);
                }
            }
        }
    }

    let all_syns_raw: Vec<u32> = out
        .lemmas
        .keys()
        .chain(out.phrases.keys())
        .copied()
        .collect();
    for &syn in &all_syns_raw {
        let mut ex_all: Vec<String> = syn_excludes.get(&syn).cloned().unwrap_or_default();
        if slice_of(&out.lemmas, syn)
            .iter()
            .any(|l| out.senses.get(l).is_some_and(|s| s.len() == 1))
        {
            for &p in slice_of(&out.parents, syn) {
                if let Some(pex) = syn_excludes.get(&p) {
                    for item in pex {
                        push_unique(&mut ex_all, item.clone());
                    }
                }
            }
        }
        let keys = || {
            slice_of(&out.lemmas, syn)
                .iter()
                .chain(slice_of(&out.phrases, syn))
        };
        if !ex_all.is_empty() {
            for k in keys() {
                let entry = out.excludes_edges.entry(k.clone()).or_default();
                for item in &ex_all {
                    if item != k {
                        push_unique(entry, item.clone());
                    }
                }
            }
        }
        if let Some(hp) = syn_has_part.get(&syn) {
            for k in keys() {
                let entry = out.has_part_edges.entry(k.clone()).or_default();
                for item in hp {
                    if item != k {
                        push_unique(entry, item.clone());
                    }
                }
            }
        }
    }

    let mut all_syns = all_syns_raw;
    all_syns.sort_unstable();
    all_syns.dedup();
    let mut vis_buf: Vec<u32> = Vec::with_capacity(32);
    for syn in all_syns {
        vis_buf.clear();
        vis_buf.push(syn);
        let mut cursor = 0usize;
        while cursor < vis_buf.len() && vis_buf.len() < 64 {
            let Some(&cur) = vis_buf.get(cursor) else {
                break;
            };
            cursor += 1;
            *out.desc_count.entry(cur).or_insert(0) += 1;
            for &p in slice_of(&out.parents, cur) {
                if !vis_buf.contains(&p) {
                    vis_buf.push(p);
                }
            }
        }
    }

    out
}
