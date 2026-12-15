//! Allocator-counting integration test proving ZERO heap allocations occur during
//! `VestigeAudioEngine::process()` render quanta.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use vestige_audio::{QUANTUM_FRAMES, VestigeAudioEngine, VoiceTrigger, project_3d_to_spherical};

struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn zero_allocations_during_audio_render_quanta() {
    let mut engine = VestigeAudioEngine::new(48_000.0);
    let (az, el, dist) = project_3d_to_spherical(1.5, 0.4, -2.0);

    let mut out_l = [0.0f32; QUANTUM_FRAMES];
    let mut out_r = [0.0f32; QUANTUM_FRAMES];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);

    // Trigger Guard BLOCK (obsidian modal), Guard PASS (crystal modal), and Strata RsbHydration (Karplus-Strong)
    assert!(engine.ring.push(VoiceTrigger {
        voice_kind: 1,
        azimuth_rad: az,
        elevation_rad: el,
        distance: dist,
        param_a: 0.9,
        param_b: 1.0,
    }));
    assert!(engine.ring.push(VoiceTrigger {
        voice_kind: 2,
        azimuth_rad: -az,
        elevation_rad: 0.2,
        distance: 1.2,
        param_a: 0.85,
        param_b: 4.0,
    }));
    assert!(engine.ring.push(VoiceTrigger {
        voice_kind: 3,
        azimuth_rad: 0.2,
        elevation_rad: 0.0,
        distance: 1.0,
        param_a: 0.3,
        param_b: 0.0,
    }));

    let mut energy = 0.0f32;
    for _ in 0..32 {
        engine.process(&mut out_l, &mut out_r);
        for i in 0..QUANTUM_FRAMES {
            energy += out_l[i].abs() + out_r[i].abs();
        }
    }

    COUNTING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(
        allocs, 0,
        "DSP process() must perform ZERO heap allocations"
    );
    assert!(
        energy > 0.1,
        "DSP engine must produce non-silent audio output"
    );
}
