use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use strata::store::StrataStore;

type SupersededEntry = (u64, Arc<HashSet<String>>);
type SupersededCacheMap = HashMap<PathBuf, SupersededEntry>;

static CACHE: OnceLock<Mutex<SupersededCacheMap>> = OnceLock::new();

pub(super) fn superseded_ids_cached(data_dir: &Path, store: &StrataStore) -> HashSet<String> {
    let seq = store.log().head().last_acked_seq;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_seq, set)) = guard.get(data_dir)
            && *cached_seq == seq
        {
            return (**set).clone();
        }
    }
    let fresh: HashSet<String> = store
        .supersession_pairs()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(data_dir.to_path_buf(), (seq, Arc::new(fresh.clone())));
    }
    fresh
}
