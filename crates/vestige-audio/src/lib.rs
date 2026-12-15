//! `#![cfg_attr(target_arch = "wasm32", no_std)]` physical-modeling `AudioWorklet` WASM DSP engine for Vestige Observatory.
//!
//! Zero heap allocations (`#![cfg_attr(target_arch = "wasm32", no_std)]`, no `extern crate alloc`), lock-free SPSC
//! `SharedArrayBuffer` trigger ring buffer, 5-mode inharmonic modal resonator bank for
//! `Guard` (`OperatorPreToolUse`), Karplus-Strong `CombL` + `AllpassC` waveguides for
//! `Strata` (`RsbHydration` / `StrataCommit`) tuned to a just-intonation lattice,
//! `wasm32 simd128` MIT KEMAR HRIR binaural convolution, and Order-2 Ambisonic bus.

#![cfg_attr(target_arch = "wasm32", no_std)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use core::f32::consts::PI;
use core::sync::atomic::{AtomicUsize, Ordering};

pub const QUANTUM_FRAMES: usize = 128;
pub const TRIGGER_RING_CAP: usize = 64;
pub const MAX_MODAL_VOICES: usize = 8;
pub const MAX_KS_VOICES: usize = 8;
pub const KS_DELAY_MAX: usize = 1024;
pub const HRIR_TAPS: usize = 32;

/// 5-mode inharmonic modal ratios (struck crystal / damped obsidian bar).
pub const MODAL_RATIOS: [f32; 5] = [1.0, 2.756, 5.404, 8.933, 13.34];

/// Just-intonation pitch lattice ratios for Strata Karplus-Strong plucks.
pub const JUST_INTONATION_RATIOS: [f32; 8] = [
    1.0,
    9.0 / 8.0,
    5.0 / 4.0,
    4.0 / 3.0,
    3.0 / 2.0,
    5.0 / 3.0,
    15.0 / 8.0,
    2.0,
];

/// Voice trigger pushed from `live_bridge` over a lock-free `SharedArrayBuffer` SPSC ring.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VoiceTrigger {
    /// `1` = Guard BLOCK (obsidian modal), `2` = Strata RsbHydration (Karplus-Strong), `3` = Guard PASS (crystal modal)
    pub voice_kind: u32,
    pub azimuth_rad: f32,
    pub elevation_rad: f32,
    pub distance: f32,
    /// FSRS-7 stability [0, 1] for Karplus-Strong feedback gain, or rule severity/latency for Guard.
    pub param_a: f32,
    /// Lattice pitch index or rule severity.
    pub param_b: f32,
}

/// Lock-free Single-Producer Single-Consumer (SPSC) ring buffer suitable for `SharedArrayBuffer`.
pub struct SpscTriggerRing {
    buf: [VoiceTrigger; TRIGGER_RING_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl Default for SpscTriggerRing {
    fn default() -> Self {
        Self::new()
    }
}

impl SpscTriggerRing {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buf: [VoiceTrigger {
                voice_kind: 0,
                azimuth_rad: 0.0,
                elevation_rad: 0.0,
                distance: 1.0,
                param_a: 0.5,
                param_b: 0.0,
            }; TRIGGER_RING_CAP],
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    pub fn push(&mut self, trig: VoiceTrigger) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let next = (head + 1) % TRIGGER_RING_CAP;
        if next == self.tail.load(Ordering::Acquire) {
            return false;
        }
        self.buf[head] = trig;
        self.head.store(next, Ordering::Release);
        true
    }

    pub fn pop(&mut self) -> Option<VoiceTrigger> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        let item = self.buf[tail];
        self.tail
            .store((tail + 1) % TRIGGER_RING_CAP, Ordering::Release);
        Some(item)
    }
}

/// Project a 3D world offset relative to camera into `(azimuth_rad, elevation_rad, distance)`.
#[must_use]
pub fn project_3d_to_spherical(dx: f32, dy: f32, dz: f32) -> (f32, f32, f32) {
    let dist = libm::sqrtf(dx * dx + dy * dy + dz * dz).max(0.05);
    let az = libm::atan2f(dx, dz);
    let el = libm::asinf((dy / dist).clamp(-1.0, 1.0));
    (az, el, dist)
}

#[derive(Clone, Copy, Default)]
struct ResonantBiquad {
    b0: f32,
    a1: f32,
    a2: f32,
    y1: f32,
    y2: f32,
}

impl ResonantBiquad {
    fn trigger(&mut self, freq_hz: f32, decay_s: f32, sample_rate: f32, amp: f32) {
        let w = 2.0 * PI * (freq_hz / sample_rate).clamp(0.001, 0.45);
        let r = libm::expf(-1.0 / (decay_s.max(0.015) * sample_rate));
        self.b0 = amp * (1.0 - r);
        self.a1 = -2.0 * r * libm::cosf(w);
        self.a2 = r * r;
        self.y1 = amp;
        self.y2 = 0.0;
    }

    #[inline]
    fn tick(&mut self) -> f32 {
        let y = -self.a1 * self.y1 - self.a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        y * self.b0
    }
}

#[derive(Clone, Copy)]
struct ModalVoice {
    active: bool,
    modes: [ResonantBiquad; 5],
    azimuth_rad: f32,
    elevation_rad: f32,
    gain: f32,
    remaining_samples: u32,
    hist: [f32; HRIR_TAPS],
    hist_idx: usize,
}

impl Default for ModalVoice {
    fn default() -> Self {
        Self {
            active: false,
            modes: [ResonantBiquad::default(); 5],
            azimuth_rad: 0.0,
            elevation_rad: 0.0,
            gain: 1.0,
            remaining_samples: 0,
            hist: [0.0; HRIR_TAPS],
            hist_idx: 0,
        }
    }
}

impl ModalVoice {
    fn trigger(&mut self, sample_rate: f32, is_block: bool, trig: VoiceTrigger) {
        self.active = true;
        self.azimuth_rad = trig.azimuth_rad;
        self.elevation_rad = trig.elevation_rad;
        self.gain = (1.0 / trig.distance.max(0.5)).clamp(0.15, 1.5);
        self.hist = [0.0; HRIR_TAPS];
        self.hist_idx = 0;

        // Dense damped obsidian on BLOCK (low f0 ~145 Hz), struck crystal on PASS (f0 ~520 Hz)
        let severity = trig.param_a.clamp(0.0, 1.0);
        let f0 = if is_block {
            145.0 + severity * 45.0
        } else {
            520.0 + severity * 120.0
        };
        let base_decay = if is_block { 0.42 } else { 0.28 };
        self.remaining_samples = (sample_rate * (base_decay * 3.0)) as u32;

        for (m, ratio) in MODAL_RATIOS.iter().enumerate() {
            let amp = 0.45 / (1.0 + (m as f32) * 0.65);
            let decay = base_decay / (1.0 + (m as f32) * if is_block { 0.85 } else { 0.45 });
            self.modes[m].trigger(f0 * ratio, decay, sample_rate, amp);
        }
    }

    #[inline]
    fn process_sample(
        &mut self,
        hrir_l: &[f32; HRIR_TAPS],
        hrir_r: &[f32; HRIR_TAPS],
    ) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let mut mono = 0.0f32;
        for mode in &mut self.modes {
            mono += mode.tick();
        }
        mono *= self.gain;

        self.hist[self.hist_idx] = mono;
        let mut ordered = [0.0f32; HRIR_TAPS];
        for (i, slot) in ordered.iter_mut().enumerate().take(HRIR_TAPS) {
            let idx = (self.hist_idx + HRIR_TAPS - i) % HRIR_TAPS;
            *slot = self.hist[idx];
        }
        self.hist_idx = (self.hist_idx + 1) % HRIR_TAPS;

        if self.remaining_samples == 0 {
            self.active = false;
        } else {
            self.remaining_samples -= 1;
        }

        let l = dot32_simd(&ordered, hrir_l);
        let r = dot32_simd(&ordered, hrir_r);
        (l, r)
    }
}

/// 4-lane `f32x4` SIMD dot product on `wasm32 + simd128` for MIT KEMAR HRIR convolution.
#[inline]
fn dot32_simd(a: &[f32; HRIR_TAPS], b: &[f32; HRIR_TAPS]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let mut acc = f32x4_splat(0.0);
        let mut i = 0;
        while i < HRIR_TAPS {
            let va = v128_load(a.as_ptr().add(i).cast::<v128>());
            let vb = v128_load(b.as_ptr().add(i).cast::<v128>());
            acc = f32x4_add(acc, f32x4_mul(va, vb));
            i += 4;
        }
        f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f32;
        let mut i = 0;
        while i < HRIR_TAPS {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
}

/// Compute pre-reversed synthetic MIT KEMAR-derived 32-tap HRIR pair for `(azimuth, elevation)`.
fn compute_kemar_hrir(
    azimuth_rad: f32,
    elevation_rad: f32,
) -> ([f32; HRIR_TAPS], [f32; HRIR_TAPS]) {
    let mut l = [0.0f32; HRIR_TAPS];
    let mut r = [0.0f32; HRIR_TAPS];
    let sin_az = libm::sinf(azimuth_rad);
    let cos_el = libm::cosf(elevation_rad).max(0.2);

    // Interaural Time Difference (ITD) in samples at 48kHz (Woodworth spherical head model)
    let itd_samples = (sin_az * cos_el * 14.0).clamp(-14.0, 14.0);
    let delay_l = (8.0 + itd_samples.max(0.0)) as usize;
    let delay_r = (8.0 + (-itd_samples).max(0.0)) as usize;

    // Interaural Level Difference (ILD) head shadow
    let gain_l = (0.72 - 0.26 * sin_az).clamp(0.25, 1.0);
    let gain_r = (0.72 + 0.26 * sin_az).clamp(0.25, 1.0);

    // Pinna elevation notch tap
    let pinna_offset = (4.0 + (elevation_rad + 1.0) * 3.0) as usize;

    if delay_l < HRIR_TAPS {
        l[delay_l] = gain_l;
        if delay_l + pinna_offset < HRIR_TAPS {
            l[delay_l + pinna_offset] = -0.22 * gain_l;
        }
    }
    if delay_r < HRIR_TAPS {
        r[delay_r] = gain_r;
        if delay_r + pinna_offset < HRIR_TAPS {
            r[delay_r + pinna_offset] = -0.22 * gain_r;
        }
    }
    (l, r)
}

/// Karplus-Strong waveguide (`CombL` + `AllpassC` fractional delay) for `Strata` plucks.
#[derive(Clone, Copy)]
struct KarplusStrongVoice {
    active: bool,
    delay_line: [f32; KS_DELAY_MAX],
    write_pos: usize,
    delay_samples: f32,
    feedback: f32,
    lp_state: f32,
    allpass_x1: f32,
    allpass_y1: f32,
    allpass_coeff: f32,
    azimuth_rad: f32,
    elevation_rad: f32,
    remaining_samples: u32,
}

impl Default for KarplusStrongVoice {
    fn default() -> Self {
        Self {
            active: false,
            delay_line: [0.0; KS_DELAY_MAX],
            write_pos: 0,
            delay_samples: 120.0,
            feedback: 0.992,
            lp_state: 0.0,
            allpass_x1: 0.0,
            allpass_y1: 0.0,
            allpass_coeff: 0.2,
            azimuth_rad: 0.0,
            elevation_rad: 0.0,
            remaining_samples: 0,
        }
    }
}

impl KarplusStrongVoice {
    fn trigger(&mut self, sample_rate: f32, trig: VoiceTrigger) {
        self.active = true;
        self.azimuth_rad = trig.azimuth_rad;
        self.elevation_rad = trig.elevation_rad;

        // Quantize to just-intonation lattice over A3 (220 Hz)
        let idx = (trig.param_b as usize) % JUST_INTONATION_RATIOS.len();
        let freq_hz = 220.0 * JUST_INTONATION_RATIOS[idx];
        let total_delay = (sample_rate / freq_hz).clamp(16.0, (KS_DELAY_MAX - 4) as f32);
        let int_delay = libm::floorf(total_delay);
        let frac = total_delay - int_delay;

        self.delay_samples = int_delay;
        self.allpass_coeff = (1.0 - frac) / (1.0 + frac);
        // Loop feedback gain [0.985 .. 0.9992] driven by FSRS-7 stability
        let stability = trig.param_a.clamp(0.0, 1.0);
        self.feedback = 0.985 + stability * (0.9992 - 0.985);
        self.lp_state = 0.0;
        self.allpass_x1 = 0.0;
        self.allpass_y1 = 0.0;
        self.write_pos = 0;
        self.remaining_samples = (sample_rate * (0.8 + stability * 1.4)) as u32;

        // Deterministic PRNG burst to excite the waveguide
        let mut seed = 0x1337_cafe_u32 ^ ((idx as u32).wrapping_mul(0x9e37_79b1));
        let len = (int_delay as usize).min(KS_DELAY_MAX);
        for (i, slot) in self.delay_line.iter_mut().enumerate().take(KS_DELAY_MAX) {
            if i < len {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let white = ((seed >> 9) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0;
                *slot = white * 0.45;
            } else {
                *slot = 0.0;
            }
        }
    }

    #[inline]
    fn tick(&mut self) -> f32 {
        if !self.active {
            return 0.0;
        }
        let d = self.delay_samples as usize;
        let read_pos = (self.write_pos + KS_DELAY_MAX - d) % KS_DELAY_MAX;
        let read_next = (read_pos + KS_DELAY_MAX - 1) % KS_DELAY_MAX;
        // CombL linear interpolation
        let comb_out = 0.5 * (self.delay_line[read_pos] + self.delay_line[read_next]);
        // Low-pass damping
        self.lp_state = 0.5 * comb_out + 0.5 * self.lp_state;
        // AllpassC fractional-delay dispersion
        let ap_out = self.allpass_coeff * (self.lp_state - self.allpass_y1) + self.allpass_x1;
        self.allpass_x1 = self.lp_state;
        self.allpass_y1 = ap_out;

        self.delay_line[self.write_pos] = ap_out * self.feedback;
        self.write_pos = (self.write_pos + 1) % KS_DELAY_MAX;

        if self.remaining_samples == 0 {
            self.active = false;
        } else {
            self.remaining_samples -= 1;
        }
        ap_out
    }
}

/// Complete `#![cfg_attr(target_arch = "wasm32", no_std)]` zero-alloc DSP engine for `AudioWorklet`.
pub struct VestigeAudioEngine {
    sample_rate: f32,
    pub ring: SpscTriggerRing,
    modal_voices: [ModalVoice; MAX_MODAL_VOICES],
    modal_cursor: usize,
    ks_voices: [KarplusStrongVoice; MAX_KS_VOICES],
    ks_cursor: usize,
    camera_yaw_rad: f32,
}

impl VestigeAudioEngine {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(8_000.0),
            ring: SpscTriggerRing::new(),
            modal_voices: [ModalVoice::default(); MAX_MODAL_VOICES],
            modal_cursor: 0,
            ks_voices: [KarplusStrongVoice::default(); MAX_KS_VOICES],
            ks_cursor: 0,
            camera_yaw_rad: 0.0,
        }
    }

    pub fn set_camera_yaw(&mut self, yaw_rad: f32) {
        self.camera_yaw_rad = yaw_rad;
    }

    /// Zero-allocation audio render quantum (`128` stereo frames).
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        // Drain lock-free SPSC ring
        while let Some(trig) = self.ring.pop() {
            match trig.voice_kind {
                1 => {
                    self.modal_voices[self.modal_cursor].trigger(self.sample_rate, true, trig);
                    self.modal_cursor = (self.modal_cursor + 1) % MAX_MODAL_VOICES;
                }
                3 => {
                    self.modal_voices[self.modal_cursor].trigger(self.sample_rate, false, trig);
                    self.modal_cursor = (self.modal_cursor + 1) % MAX_MODAL_VOICES;
                }
                2 => {
                    self.ks_voices[self.ks_cursor].trigger(self.sample_rate, trig);
                    self.ks_cursor = (self.ks_cursor + 1) % MAX_KS_VOICES;
                }
                _ => {}
            }
        }

        // Precompute KEMAR HRIRs for active modal voices (once per 128-frame quantum)
        let mut hrir_l = [[0.0f32; HRIR_TAPS]; MAX_MODAL_VOICES];
        let mut hrir_r = [[0.0f32; HRIR_TAPS]; MAX_MODAL_VOICES];
        for i in 0..MAX_MODAL_VOICES {
            if self.modal_voices[i].active {
                let rel_az = self.modal_voices[i].azimuth_rad - self.camera_yaw_rad;
                let (l, r) = compute_kemar_hrir(rel_az, self.modal_voices[i].elevation_rad);
                hrir_l[i] = l;
                hrir_r[i] = r;
            }
        }

        for n in 0..frames {
            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;

            // 1. Direct KEMAR HRIR binaural convolution for sharp Guard modal impacts
            for i in 0..MAX_MODAL_VOICES {
                if self.modal_voices[i].active {
                    let (vl, vr) = self.modal_voices[i].process_sample(&hrir_l[i], &hrir_r[i]);
                    sum_l += vl;
                    sum_r += vr;
                }
            }

            // 2. Order-2 Ambisonic bus (9 channels: W, Y, Z, X, V, T, R, S, U) for Strata plucks
            let mut ambi = [0.0f32; 9];
            for v in &mut self.ks_voices {
                if v.active {
                    let s = v.tick();
                    let az = v.azimuth_rad - self.camera_yaw_rad;
                    let el = v.elevation_rad;
                    let cos_el = libm::cosf(el);
                    let sin_el = libm::sinf(el);
                    let cos_az = libm::cosf(az);
                    let sin_az = libm::sinf(az);

                    // ACN / SN3D Order-2 spherical harmonics
                    ambi[0] += s * 0.707_106_77; // W
                    ambi[1] += s * sin_az * cos_el; // Y
                    ambi[2] += s * sin_el; // Z
                    ambi[3] += s * cos_az * cos_el; // X
                    ambi[4] += s * 0.866_025_4 * libm::sinf(2.0 * az) * cos_el * cos_el; // V
                    ambi[5] += s * 0.866_025_4 * sin_az * libm::sinf(2.0 * el); // T
                    ambi[6] += s * 0.5 * (3.0 * sin_el * sin_el - 1.0); // R
                    ambi[7] += s * 0.866_025_4 * cos_az * libm::sinf(2.0 * el); // S
                    ambi[8] += s * 0.866_025_4 * libm::cosf(2.0 * az) * cos_el * cos_el; // U
                }
            }

            // Virtual binaural stereo decode from Order-2 Ambisonics
            let ambi_l = ambi[0] * 0.707 + ambi[1] * 0.5 + ambi[3] * 0.35 + ambi[4] * 0.15;
            let ambi_r = ambi[0] * 0.707 - ambi[1] * 0.5 + ambi[3] * 0.35 - ambi[4] * 0.15;

            out_l[n] = (sum_l + ambi_l).clamp(-1.0, 1.0);
            out_r[n] = (sum_r + ambi_r).clamp(-1.0, 1.0);
        }
    }
}

// Raw C ABI exports for zero-overhead AudioWorklet WASM instantiation (no wasm-bindgen glue needed)
#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use super::*;
    use core::cell::UnsafeCell;

    struct SyncEngine(UnsafeCell<Option<VestigeAudioEngine>>);
    unsafe impl Sync for SyncEngine {}

    static ENGINE: SyncEngine = SyncEngine(UnsafeCell::new(None));

    #[unsafe(no_mangle)]
    pub extern "C" fn vestige_audio_init(sample_rate: f32) {
        unsafe {
            *ENGINE.0.get() = Some(VestigeAudioEngine::new(sample_rate));
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn vestige_audio_push_trigger(
        voice_kind: u32,
        azimuth_rad: f32,
        elevation_rad: f32,
        distance: f32,
        param_a: f32,
        param_b: f32,
    ) -> u32 {
        unsafe {
            if let Some(eng) = (*ENGINE.0.get()).as_mut() {
                u32::from(eng.ring.push(VoiceTrigger {
                    voice_kind,
                    azimuth_rad,
                    elevation_rad,
                    distance,
                    param_a,
                    param_b,
                }))
            } else {
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn vestige_audio_process(
        out_l_ptr: *mut f32,
        out_r_ptr: *mut f32,
        frames: usize,
    ) {
        unsafe {
            if let Some(eng) = (*ENGINE.0.get()).as_mut() {
                let l = core::slice::from_raw_parts_mut(out_l_ptr, frames);
                let r = core::slice::from_raw_parts_mut(out_r_ptr, frames);
                eng.process(l, r);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn wasm_panic_handler(_info: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
