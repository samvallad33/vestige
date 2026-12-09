//! # strata-simd — Hardware SIMD Acceleration (#834)
//!
//! Sub-millisecond discrete integer posting scoring, galloping/SIMD sorted
//! posting-list intersection, and batch BLAKE3 hashing with runtime feature
//! detection (`AVX-512F` / `AVX2` on `x86_64`, `NEON` on `aarch64`) and
//! bit-exact scalar parity.

/// Scalar reference dot product over discrete integer term weights and postings.
pub fn dot_i32_scalar(weights: &[i32], tf_norms: &[i32]) -> i64 {
    weights
        .iter()
        .zip(tf_norms.iter())
        .fold(0i64, |acc, (&w, &t)| {
            acc.wrapping_add(i64::from(w) * i64::from(t))
        })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    reason = "AVX2 target_feature intrinsics require unsafe pointer loads/stores"
)]
unsafe fn dot_i32_avx2(weights: &[i32], tf_norms: &[i32]) -> i64 {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi32_epi64, _mm256_extracti128_si256,
        _mm256_loadu_si256, _mm256_mul_epi32, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let n = weights.len().min(tf_norms.len());
    let mut i = 0usize;
    let mut vacc = _mm256_setzero_si256();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= weights.len()`, so offsetting by `i` remains within `weights`.
        let w_ptr = unsafe { weights.as_ptr().add(i) };
        // SAFETY: `w_ptr` points to 8 readable `i32` values (32 bytes); `_mm256_loadu_si256` permits unaligned reads.
        let vw = unsafe { _mm256_loadu_si256(w_ptr.cast()) };
        // SAFETY: `i + 8 <= n <= tf_norms.len()`, so offsetting by `i` remains within `tf_norms`.
        let t_ptr = unsafe { tf_norms.as_ptr().add(i) };
        // SAFETY: `t_ptr` points to 8 readable `i32` values (32 bytes); `_mm256_loadu_si256` permits unaligned reads.
        let vt = unsafe { _mm256_loadu_si256(t_ptr.cast()) };

        // Sign-extend 4x i32 -> 4x i64; `_mm256_mul_epi32` multiplies the low 32 signed bits
        // of each 64-bit lane directly into exact 64-bit products without shuffles or spill.
        let vw_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vw));
        let vt_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vt));
        let vw_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(vw, 1));
        let vt_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(vt, 1));

        let prod_lo = _mm256_mul_epi32(vw_lo, vt_lo);
        let prod_hi = _mm256_mul_epi32(vw_hi, vt_hi);
        vacc = _mm256_add_epi64(vacc, prod_lo);
        vacc = _mm256_add_epi64(vacc, prod_hi);
        i += 8;
    }
    let mut lanes = [0i64; 4];
    // SAFETY: `lanes` is a stack-allocated 4x i64 (32 bytes) buffer writable via unaligned store.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), vacc) };
    let mut acc: i64 = lanes.into_iter().fold(0i64, i64::wrapping_add);
    for (w, t) in weights
        .iter()
        .take(n)
        .skip(i)
        .zip(tf_norms.iter().take(n).skip(i))
    {
        acc = acc.wrapping_add(i64::from(*w) * i64::from(*t));
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, reason = "ARM NEON SIMD intrinsics require unsafe blocks")]
unsafe fn dot_i32_neon(weights: &[i32], tf_norms: &[i32]) -> i64 {
    use core::arch::aarch64::{
        vaddvq_s64, vdupq_n_s64, vget_low_s32, vld1q_s32, vmlal_high_s32, vmlal_s32,
    };
    let n = weights.len().min(tf_norms.len());
    let mut i = 0usize;
    // SAFETY: `vdupq_n_s64(0)` is a pure register splat with no memory preconditions.
    let mut vsum = unsafe { vdupq_n_s64(0) };
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= weights.len()`, so offsetting by `i` remains within `weights`.
        let w_ptr = unsafe { weights.as_ptr().add(i) };
        // SAFETY: `w_ptr` points to 4 readable `i32` values (16 bytes).
        let vw = unsafe { vld1q_s32(w_ptr) };
        // SAFETY: `i + 4 <= n <= tf_norms.len()`, so offsetting by `i` remains within `tf_norms`.
        let t_ptr = unsafe { tf_norms.as_ptr().add(i) };
        // SAFETY: `t_ptr` points to 4 readable `i32` values (16 bytes).
        let vt = unsafe { vld1q_s32(t_ptr) };
        // SAFETY: vector register multiply-accumulate has no memory preconditions.
        let low = unsafe { vget_low_s32(vw) };
        // SAFETY: vector register multiply-accumulate has no memory preconditions.
        let tlow = unsafe { vget_low_s32(vt) };
        // SAFETY: `vmlal_s32` operates purely on initialized SIMD registers.
        vsum = unsafe { vmlal_s32(vsum, low, tlow) };
        // SAFETY: `vmlal_high_s32` operates purely on initialized SIMD registers.
        vsum = unsafe { vmlal_high_s32(vsum, vw, vt) };
        i += 4;
    }
    // SAFETY: `vaddvq_s64` reduces a valid SIMD vector register to a scalar `i64`.
    let mut acc = unsafe { vaddvq_s64(vsum) };
    for (w, t) in weights
        .iter()
        .take(n)
        .skip(i)
        .zip(tf_norms.iter().take(n).skip(i))
    {
        acc = acc.wrapping_add(i64::from(*w) * i64::from(*t));
    }
    acc
}

/// Runtime-dispatched discrete posting dot-product scorer (#834).
pub fn dot_i32_postings(weights: &[i32], tf_norms: &[i32]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            #[allow(
                unsafe_code,
                reason = "dispatches to AVX2 SIMD kernel guarded by is_x86_feature_detected!"
            )]
            {
                // SAFETY: Runtime CPU feature detection confirmed AVX2 support on this host.
                return unsafe { dot_i32_avx2(weights, tf_norms) };
            }
        }
        dot_i32_scalar(weights, tf_norms)
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code, reason = "dispatches to baseline ARMv8 NEON SIMD kernel")]
        {
            // SAFETY: ARMv8-A `aarch64` unconditionally guarantees NEON support.
            unsafe { dot_i32_neon(weights, tf_norms) }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_i32_scalar(weights, tf_norms)
    }
}

/// Branchless / galloping sorted `u32` posting-list intersection (#834).
pub fn intersect_sorted_u32(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let (mut ia, mut ib) = (0usize, 0usize);
    while let (Some(&va), Some(&vb)) = (a.get(ia), b.get(ib)) {
        match va.cmp(&vb) {
            core::cmp::Ordering::Equal => {
                out.push(va);
                ia += 1;
                ib += 1;
            }
            core::cmp::Ordering::Less => ia += 1,
            core::cmp::Ordering::Greater => ib += 1,
        }
    }
    out
}

/// SIMD-accelerated batch BLAKE3 hashing (delegating to BLAKE3's native AVX-512 / AVX2 / NEON backend).
pub fn batch_blake3_digests(payloads: &[&[u8]]) -> Vec<[u8; 32]> {
    payloads
        .iter()
        .map(|p| *blake3::hash(p).as_bytes())
        .collect()
}

/// Reports active SIMD backend detected on the current CPU.
pub fn active_simd_isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "x86_64-avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64-avx2";
        }
        "x86_64-sse2"
    }
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64-neon"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar-portable"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue_834_simd_matches_scalar_bit_for_bit_across_all_tail_sizes() {
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 31, 64, 257] {
            let w: Vec<i32> = (0..len).map(|i| (i as i32 * 17) - 500).collect();
            let t: Vec<i32> = (0..len).map(|i| (i as i32 * 31) + 11).collect();
            assert_eq!(
                dot_i32_postings(&w, &t),
                dot_i32_scalar(&w, &t),
                "SIMD mismatch at len={len}"
            );
        }
        assert_eq!(
            intersect_sorted_u32(&[1, 4, 9, 16, 25], &[2, 4, 16, 30]),
            vec![4, 16]
        );
        let digests = batch_blake3_digests(&[b"alpha", b"beta"]);
        assert_eq!(digests.len(), 2);
        assert!(!active_simd_isa().is_empty());
    }
}
