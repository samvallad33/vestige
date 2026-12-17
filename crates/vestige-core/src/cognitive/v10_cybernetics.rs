//! Track 2 Ecological Psychology, Motor Control & Cybernetics (`V10-01`, `V10-02`):
//! Bernstein Degrees-of-Freedom Earned Autonomy Governor and W. Ross Ashby Second-Order
//! Homeostatic Step-Regulator.

use std::collections::BTreeMap;

use crate::cognitive::Q16_ONE;

/// Default bounded editable files in `DofPhase::Frozen` (`<= 4` files), permitting
/// atomic `.h`/`.cpp` + test or trait/impl multi-file edits without deadlock (`FP-62`).
pub const FROZEN_MAX_FILES_ALLOWED: usize = 4;
/// Editable files per turn once released by consecutive green verifications.
pub const RELEASED_MAX_FILES_ALLOWED: usize = 8;

/// Earned autonomy degrees-of-freedom phase (`V10-01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DofPhase {
    /// Bounded `<= 4`-file diff regime under volatility or initial entry (permits `.h`/`.cpp` & trait/impl pairs).
    Frozen,
    /// Wide multi-file atomic refactoring permitted after consecutive green proof.
    Released,
}

/// Per-module Bernstein DoF state record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleDofState {
    /// Fixed-point coordination stability index in `Q16.16` (`0..=65_536`).
    pub stability_q16: i64,
    /// Consecutive clean passing verifications on this module.
    pub clean_streak: u32,
    /// Current degrees-of-freedom phase.
    pub phase: DofPhase,
    /// Maximum editable files per turn before verification.
    pub max_files_allowed: usize,
}

/// Nikolai Bernstein Freezing & Releasing Degrees-of-Freedom Governor (`V10-01`).
#[derive(Clone, Debug)]
pub struct BernsteinDofGovernor {
    modules: BTreeMap<String, ModuleDofState>,
    release_streak_threshold: u32,
}

impl Default for BernsteinDofGovernor {
    fn default() -> Self {
        Self::new(3)
    }
}

impl BernsteinDofGovernor {
    /// Creates a Bernstein DoF governor releasing after `release_streak_threshold` green cycles.
    #[must_use]
    pub fn new(release_streak_threshold: u32) -> Self {
        Self {
            modules: BTreeMap::new(),
            release_streak_threshold: release_streak_threshold.max(1),
        }
    }

    /// Reads current module DoF state (defaulting safely to `Frozen`, `max_files_allowed = 4`).
    #[must_use]
    pub fn state_for(&self, module: &str) -> ModuleDofState {
        self.modules.get(module).cloned().unwrap_or(ModuleDofState {
            stability_q16: 16_384,
            clean_streak: 0,
            phase: DofPhase::Frozen,
            max_files_allowed: FROZEN_MAX_FILES_ALLOWED,
        })
    }

    /// True if editing `touched_file_count` coordinated files in `module` is permitted.
    #[must_use]
    pub fn permits_file_count(&self, module: &str, touched_file_count: usize) -> bool {
        touched_file_count <= self.state_for(module).max_files_allowed
    }

    /// Records a verified green pass or regression/rupture and updates DoF phase immediately.
    pub fn record_outcome(&mut self, module: &str, clean_green: bool) -> ModuleDofState {
        let mut st = self.state_for(module);
        if clean_green {
            st.clean_streak = st.clean_streak.saturating_add(1);
            st.stability_q16 = st.stability_q16.saturating_add(16_384).clamp(0, Q16_ONE);
            if st.clean_streak >= self.release_streak_threshold && st.stability_q16 >= 49_152 {
                st.phase = DofPhase::Released;
                st.max_files_allowed = RELEASED_MAX_FILES_ALLOWED;
            }
        } else {
            // Immediate snap-back to bounded Frozen DoF (`<= 4` files) on regression/rupture.
            st.clean_streak = 0;
            st.stability_q16 = 0;
            st.phase = DofPhase::Frozen;
            st.max_files_allowed = FROZEN_MAX_FILES_ALLOWED;
        }
        self.modules.insert(module.to_string(), st.clone());
        st
    }
}

/// Three domain-agnostic essential variables monitored by Ashby Homeostat (`V10-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EssentialVariables {
    /// Blocked / retried gate ratio scaled in `Q16.16` (`0..=65_536`).
    pub gate_thrash_q16: i64,
    /// Recalled handle entropy in `Q16.16`.
    pub handle_entropy_q16: i64,
    /// Turns required per verified green milestone scaled in `Q16.16` (`1.0 = 65_536`).
    pub turns_to_green_q16: i64,
}

/// Discrete lattice parameters controlled by second-order homeostatic step-changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomeostatParameters {
    /// Step index on the bounded discrete lattice (`0..=3`).
    pub lattice_level: usize,
    /// FSRS half-life multiplier in `Q16.16`.
    pub fsrs_half_life_mult_q16: i64,
    /// Coupling aperture sensitivity threshold in `Q16.16`.
    pub grip_threshold_q16: i64,
    /// Bernstein DoF release streak stiffness.
    pub dof_release_streak: u32,
}

const BASELINE_HOMEOSTAT: HomeostatParameters = HomeostatParameters {
    lattice_level: 0,
    fsrs_half_life_mult_q16: 65_536,
    grip_threshold_q16: 49_152,
    dof_release_streak: 2,
};

const HOME_LATTICE: [HomeostatParameters; 4] = [
    BASELINE_HOMEOSTAT,
    HomeostatParameters {
        lattice_level: 1,
        fsrs_half_life_mult_q16: 81_920,
        grip_threshold_q16: 40_960,
        dof_release_streak: 3,
    },
    HomeostatParameters {
        lattice_level: 2,
        fsrs_half_life_mult_q16: 98_304,
        grip_threshold_q16: 32_768,
        dof_release_streak: 4,
    },
    HomeostatParameters {
        lattice_level: 3,
        fsrs_half_life_mult_q16: 131_072,
        grip_threshold_q16: 24_576,
        dof_release_streak: 6,
    },
];

/// Second-order homeostatic regulator adjusting control lattice upward when essential variables
/// leave tolerance bounds and stepping cleanly back down on recovery (`V10-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AshbyUltrastableRegulator {
    current_level: usize,
}

impl Default for AshbyUltrastableRegulator {
    fn default() -> Self {
        Self::new()
    }
}

impl AshbyUltrastableRegulator {
    /// Initializes homeostat at nominal baseline `lattice_level = 0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { current_level: 0 }
    }

    /// Current discrete control parameters.
    #[must_use]
    pub fn params(&self) -> HomeostatParameters {
        HOME_LATTICE
            .get(self.current_level)
            .copied()
            .unwrap_or(BASELINE_HOMEOSTAT)
    }

    /// Evaluates essential variables; steps up on out-of-bounds pressure, steps down cleanly
    /// toward baseline `0` on equilibrium recovery, and remains invariant at baseline `0`.
    pub fn evaluate(&mut self, vars: EssentialVariables) -> (HomeostatParameters, bool) {
        let out_of_bounds = vars.gate_thrash_q16 > 19_660
            || vars.handle_entropy_q16 > 262_144
            || vars.turns_to_green_q16 > 262_144;

        if !out_of_bounds {
            if self.current_level > 0 {
                self.current_level -= 1;
                return (self.params(), true);
            }
            return (self.params(), false);
        }

        let next = self
            .current_level
            .saturating_add(1)
            .min(HOME_LATTICE.len().saturating_sub(1));
        let stepped = next != self.current_level;
        self.current_level = next;
        (self.params(), stepped)
    }
}
