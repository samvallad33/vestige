//! Princeton WordNet 3.1 lexical relations for gated query expansion.
//!
//! Parses bundled `data.{noun,verb,adj,adv}` (pinned SHA-256 digests verified by
//! `scripts/hardcode_scan.sh` and unit tests) with zero open-class word lists.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

#[path = "wordnet/concepts.rs"]
mod concepts;
#[path = "wordnet/full.rs"]
mod full;
#[path = "wordnet/gloss.rs"]
mod gloss;
#[path = "wordnet/parse.rs"]
mod parse;
#[path = "wordnet/query.rs"]
mod query;
#[path = "wordnet/relations.rs"]
mod relations;
pub use concepts::*;
pub use full::*;
pub use gloss::*;
use parse::{norm_noun, parse};
pub use query::*;
pub use relations::*;

const DATA_NOUN: &str = include_str!("../data/wordnet-3.1/data.noun");
const DATA_VERB: &str = include_str!("../data/wordnet-3.1/data.verb");
const DATA_ADJ: &str = include_str!("../data/wordnet-3.1/data.adj");
const DATA_ADV: &str = include_str!("../data/wordnet-3.1/data.adv");

pub const DATA_NOUN_SHA256: &str =
    "2cad22fe43461ee7ae61a564ae6a518c57445c8597e53542caddb5c26a6a5d94";
pub const DATA_VERB_SHA256: &str =
    "eb1cf196dab6e1b815a1c86fa20c909fb7413b2f34250d7fe60a0fb35ef59e03";
pub const DATA_ADJ_SHA256: &str =
    "ca1033bf627eb95f6cbb2864f8990be8e6a01a3c182e7d7c7094ccf8ead242cc";
pub const DATA_ADV_SHA256: &str =
    "aea301f39ac1b24be9a880dbc6cc6331bc5391f58c7525a1b298a13c922f2ed3";

#[derive(Default)]
struct Tables {
    senses: HashMap<String, Vec<u32>>,
    phrase_senses: HashMap<String, Vec<u32>>,
    lemmas: HashMap<u32, Vec<String>>,
    phrases: HashMap<u32, Vec<String>>,
    parents: HashMap<u32, Vec<u32>>,
    children: HashMap<u32, Vec<u32>>,
    antonyms: HashMap<u32, Vec<u32>>,
    holonyms: HashMap<u32, Vec<u32>>,
    meronyms: HashMap<u32, Vec<u32>>,
    gloss_lemmas: HashMap<u32, Vec<String>>,
    compound_links: HashMap<String, Vec<String>>,
    cardinal_opposite: HashMap<String, String>,
    excludes_edges: HashMap<String, Vec<String>>,
    has_part_edges: HashMap<String, Vec<String>>,
    desc_count: HashMap<u32, u32>,
    instance_surnames: HashMap<String, Vec<u32>>,
    gloss_to_synsets: HashMap<String, Vec<u32>>,
    synset_lex_filenum: HashMap<u32, u8>,
    topic_domains: HashMap<u32, Vec<u32>>,
    proper_locations: HashSet<String>,
    lowercase_non_locations: HashSet<String>,
}

fn push_unique<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn slice_of<T>(map: &HashMap<u32, Vec<T>>, key: u32) -> &[T] {
    map.get(&key).map_or(&[], Vec::as_slice)
}

#[derive(Default)]
struct FullLexicon {
    senses: HashMap<String, Vec<u32>>,
    lemmas: HashMap<u32, Vec<String>>,
    edges: HashMap<u32, Vec<(u32, u16)>>,
    down_children: HashMap<u32, Vec<u32>>,
}

#[derive(Default)]
struct AllPosGlossTable {
    lemma_to_gloss: HashMap<String, Vec<String>>,
    gloss_to_lemmas: HashMap<String, Vec<String>>,
}

#[derive(Default)]
struct DerivationalTable {
    links: HashMap<String, Vec<String>>,
}
