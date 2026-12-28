//! Stara Total-Recall Engine: zero-LLM, zero-vector, deterministic lexical retrieval.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing,
    clippy::style,
    clippy::complexity,
    clippy::pedantic,
    clippy::nursery,
    reason = "Q16.16 fixed-point retrieval math kernels preserved bit-identical; P0 restriction denies remain active"
)]

mod fusion;
mod graph;
mod index;
mod lexical;
mod query;
mod rank;
mod seating;

// Flatten core pipeline modules into `retrieval::` while preserving exact crate visibility for all 8 stage submodules and their children (`seating::c2`, `rank::stage*`, `index::rsb`, etc.).
pub use self::fusion::adahedge_schulze_q16::{
    AdaHedgeState, SlateCandidate, rank_slate_adahedge_schulze_q16, schulze_beatpath_rank_q16,
};
pub use self::fusion::hogbom_clean_vcg_q16::{div_q16, mul_q16};
pub use self::fusion::hypergraph_mes_q16::{
    hypergraph_s2_centrality_q16, method_of_equal_shares_q16,
};
pub use self::fusion::itcc_zmsam_pid_q16::StemSam;
pub use self::fusion::kemeny_mrf::{
    ieee754_bits_to_q16, log2_u64_q16, nqc_locks_incumbent, shannon_ic_q16,
};
pub use self::fusion::pit_commensuration_q16::{
    channel_nqc_weight_q16, empirical_pit_surprisal_q16, fuse_channels_pit_nqc_q16,
};
use self::fusion::*;
pub use self::graph::eff_resistance_leverage_q16::compute_foster_leverage_q16;
pub use self::graph::ghostcurrent_mdl_q16::query_is_negated;
pub use self::graph::ghostlink_dgs::{integer_sqrt, ochiai_divergence_q16};
pub use self::graph::haar_onset_q16::compute_haar_onset_multipliers_q16;
pub use self::graph::hits_deduction_auth_q16::run_hits_q16;
pub use self::graph::tarski_do_lattice_q16::{DO_INHERIT_Q16, solve_tarski_lfp_q16};
use self::graph::*;
pub use self::lexical::ldpc_minsum_paraphrase_q16::run_normalized_minsum_bp_q16;
pub use self::rank::beam_timeline_fl_q16::matrix_profile_chains_q16;
pub use self::rank::dilworth_poset_q16::{UNMATCHED, chain_maximal_leaf, hopcroft_karp_poset};
pub use self::seating::matroid_ir_q16::{MatroidItem, solve_weighted_matroid_intersection_q16};
pub use self::seating::owen_shapley_attr_q16::{
    OwenPlayer, compute_owen_values_q16, is_vocative_address_to,
};
pub use self::seating::ruzzo_theil_q16::{ruzzo_tompa_mss_q16, theil_concentration_q16};
pub use self::seating::sr_cusum_onset_q16::{
    has_retrospective_recap_frame, page_cusum_onset_mle_q16,
};
pub mod materialized_view;
pub use self::index::*;
use self::lexical::*;
pub use self::query::*;
use self::rank::*;
use self::seating::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

// Deterministic fixed-seed FxHasher (2 cycles per u32 vs SipHash ~30 cycles; zero external deps).
#[derive(Default)]
pub(in crate::retrieval) struct DetFxHasher(u64);

impl DetFxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for DetFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_word(w);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_word(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

pub(in crate::retrieval) type DetHasher = std::hash::BuildHasherDefault<DetFxHasher>;
pub(in crate::retrieval) type DetHashMap<K, V> = HashMap<K, V, DetHasher>;
pub(in crate::retrieval) type DetHashSet<K> = HashSet<K, DetHasher>;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::OnceLock;

mod engine;
mod replay_dump;
mod wire;
pub use engine::*;
pub(in crate::retrieval) use replay_dump::*;
pub use wire::*;
