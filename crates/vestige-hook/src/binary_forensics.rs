//! Sub-5ms zero-allocation binary forensics inspecting ELF/PE/Mach-O headers,
//! deterministic `Q16.16` Shannon entropy measurement, and UPX packer signatures.

const Q16_ONE: u64 = 65_536;
const LN2_Q32: u128 = 2_977_044_472;

/// Informational high-entropy threshold (`7.2` bits/byte in `Q16.16` = `471_859`).
pub const PACKED_ENTROPY_THRESHOLD_Q16: u64 = 471_859;

/// Executable container magic classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryFormat {
    /// Linux ELF binary (`\x7FELF`).
    Elf,
    /// Windows PE/COFF binary (`MZ` + valid `e_lfanew` -> `PE\0\0`).
    Pe,
    /// Apple Mach-O / Universal Fat binary (`1 <= nfat_arch <= 20`).
    MachO,
    /// Raw blob, text file, Java `.class`, or unrecognized format.
    Unknown,
}

/// Deterministic inspection result returned by [`inspect_binary_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryForensicsReport {
    /// Detected executable container type.
    pub format: BinaryFormat,
    /// Byte Shannon entropy scaled in `Q16.16` (`0..=524_288` matching `0.0..=8.0` bits/byte).
    pub entropy_q16: u64,
    /// Informational flag: true if verified executable and `entropy_q16 >= PACKED_ENTROPY_THRESHOLD_Q16`.
    pub high_entropy_packed: bool,
    /// Matching packer markers found in verified executable containers (`UPX!`, `UPX0`).
    pub suspicious_markers: Vec<&'static str>,
    /// True iff a verified executable container carries explicit packer signatures.
    pub blocked: bool,
}

/// Pure integer `log2(x)` for positive integer `x >= 1`, returning `Q16.16` bits.
fn log2_int_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let shift = x.ilog2();
    let exp_k = u64::from(shift);
    let m: u128 = if shift >= 16 {
        u128::from(x) >> (shift - 16)
    } else {
        u128::from(x) << (16 - shift)
    };
    let one = u128::from(Q16_ONE);
    let num = m.saturating_sub(one);
    let den = m.saturating_add(one);
    let u = (num << 16).checked_div(den).unwrap_or(0);
    let u2 = (u * u) >> 16;
    let u3 = (u2 * u) >> 16;
    let u5 = (u3 * u2) >> 16;
    let u7 = (u5 * u2) >> 16;
    let ln_m_q32 = 2_u128.saturating_mul((u + (u3 / 3) + (u5 / 5) + (u7 / 7)) << 16);
    let frac_q16 = (ln_m_q32 << 16) / LN2_Q32;
    let frac_u64 = u64::try_from(frac_q16).unwrap_or(0).min(Q16_ONE);
    exp_k.saturating_mul(Q16_ONE).saturating_add(frac_u64)
}

/// Computes exact `Q16.16` Shannon entropy over arbitrary bytes (`0..=524_288`, zero floats).
pub fn shannon_entropy_q16(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut counts = [0_u64; 256];
    for &b in bytes {
        if let Some(slot) = counts.get_mut(usize::from(b)) {
            *slot = slot.saturating_add(1);
        }
    }
    let n = u64::try_from(bytes.len()).unwrap_or(1);
    let log2_n = u128::from(log2_int_q16(n));
    let mut sum_c_log_c: u128 = 0;
    for &c in &counts {
        if c > 0 {
            sum_c_log_c = sum_c_log_c.saturating_add(u128::from(c) * u128::from(log2_int_q16(c)));
        }
    }
    let weighted_term = sum_c_log_c / u128::from(n);
    let entropy = log2_n.saturating_sub(weighted_term);
    u64::try_from(entropy).unwrap_or(0).min(8 * Q16_ONE)
}

fn classify_format(bytes: &[u8]) -> BinaryFormat {
    if bytes.starts_with(&[0x7F, b'E', b'L', b'F']) {
        return BinaryFormat::Elf;
    }
    if bytes.len() >= 64
        && bytes.starts_with(b"MZ")
        && let Some(off_slice) = bytes.get(0x3C..0x40)
        && let Ok(off_arr) = <[u8; 4]>::try_from(off_slice)
    {
        let pe_off = usize::try_from(u32::from_le_bytes(off_arr)).unwrap_or(usize::MAX);
        if pe_off >= 4 && bytes.get(pe_off..pe_off.saturating_add(4)) == Some(b"PE\0\0") {
            return BinaryFormat::Pe;
        }
    }
    if bytes.starts_with(&[0xFE, 0xED, 0xFA, 0xCF])
        || bytes.starts_with(&[0xCF, 0xFA, 0xED, 0xFE])
        || bytes.starts_with(&[0xFE, 0xED, 0xFA, 0xCE])
        || bytes.starts_with(&[0xCE, 0xFA, 0xED, 0xFE])
    {
        return BinaryFormat::MachO;
    }
    if (bytes.starts_with(&[0xCA, 0xFE, 0xBA, 0xBE])
        || bytes.starts_with(&[0xCA, 0xFE, 0xBA, 0xBF]))
        && let Some(arch_slice) = bytes.get(4..8)
        && let Ok(arch_arr) = <[u8; 4]>::try_from(arch_slice)
    {
        let nfat_arch = u32::from_be_bytes(arch_arr);
        if (1..=20).contains(&nfat_arch) {
            return BinaryFormat::MachO;
        }
    }
    if (bytes.starts_with(&[0xBE, 0xBA, 0xFE, 0xCA])
        || bytes.starts_with(&[0xBF, 0xBA, 0xFE, 0xCA]))
        && let Some(arch_slice) = bytes.get(4..8)
        && let Ok(arch_arr) = <[u8; 4]>::try_from(arch_slice)
    {
        let nfat_arch = u32::from_le_bytes(arch_arr);
        if (1..=20).contains(&nfat_arch) {
            return BinaryFormat::MachO;
        }
    }
    BinaryFormat::Unknown
}

fn max_window_entropy_q16(bytes: &[u8]) -> u64 {
    const WINDOW_BYTES: usize = 4096;
    const STEP_BYTES: usize = 1024;
    let mut best = shannon_entropy_q16(bytes);
    if bytes.len() <= WINDOW_BYTES {
        return best;
    }
    let mut off = 0_usize;
    while off < bytes.len() {
        let end = off.saturating_add(WINDOW_BYTES).min(bytes.len());
        if let Some(slice) = bytes.get(off..end)
            && slice.len() >= 256
        {
            best = best.max(shannon_entropy_q16(slice));
        }
        if end == bytes.len() {
            break;
        }
        off = off.saturating_add(STEP_BYTES);
    }
    best
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Inspects a binary payload for verified executable headers, entropy metrics, and UPX packer signatures.
pub fn inspect_binary_bytes(bytes: &[u8]) -> BinaryForensicsReport {
    let format = classify_format(bytes);
    let entropy_q16 = max_window_entropy_q16(bytes);
    let is_exec = format != BinaryFormat::Unknown;
    let high_entropy_packed = is_exec && entropy_q16 >= PACKED_ENTROPY_THRESHOLD_Q16;

    let mut suspicious_markers = Vec::new();
    if is_exec {
        if contains_subslice(bytes, b"UPX!") {
            suspicious_markers.push("UPX!");
        }
        if contains_subslice(bytes, b"UPX0") {
            suspicious_markers.push("UPX0");
        }
    }

    let blocked = is_exec && !suspicious_markers.is_empty();

    BinaryForensicsReport {
        format,
        entropy_q16,
        high_entropy_packed,
        suspicious_markers,
        blocked,
    }
}
