//! Pure-Rust SHA-256, USTAR `.tar.gz`, and Deflate `.zip` archive creation
//! and fail-closed verification (zero external archive crates required).

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::write::{DeflateEncoder, GzEncoder};
use sha2::{Digest, Sha256};

pub const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open {} for hashing: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0f);
        if let (Some(&c1), Some(&c2)) = (HEX.get(hi), HEX.get(lo)) {
            out.push(char::from(c1));
            out.push(char::from(c2));
        }
    }
    out
}

pub fn write_tar_gz(archive: &Path, entries: &[(&str, &Path)]) -> Result<(), String> {
    let file = File::create(archive)
        .map_err(|e| format!("failed creating archive {}: {e}", archive.display()))?;
    let mut gz = GzEncoder::new(file, Compression::default());
    for &(name, src_path) in entries {
        let data = fs::read(src_path)
            .map_err(|e| format!("failed reading {}: {e}", src_path.display()))?;
        write_ustar_entry(&mut gz, name, &data, b'0', "")?;
    }
    gz.write_all(&[0u8; 1024])
        .map_err(|e| format!("failed writing tar trailer: {e}"))?;
    let inner = gz
        .finish()
        .map_err(|e| format!("failed finishing gzip stream: {e}"))?;
    inner
        .sync_all()
        .map_err(|e| format!("failed syncing archive {}: {e}", archive.display()))?;
    Ok(())
}

/// Writes a single USTAR tar entry. Also used by tests to craft adversarial fixtures.
pub fn write_ustar_entry<W: Write>(
    writer: &mut W,
    name: &str,
    data: &[u8],
    typeflag: u8,
    linkname: &str,
) -> Result<(), String> {
    if name.len() > 100 || linkname.len() > 100 {
        return Err(format!("tar entry name/linkname exceeds 100 bytes: {name}"));
    }
    let mut header = [0u8; 512];
    copy_slice(&mut header, 0, name.as_bytes());
    copy_slice(&mut header, 100, b"0000755\0");
    copy_slice(&mut header, 108, b"0000000\0");
    copy_slice(&mut header, 116, b"0000000\0");
    let size_oct = format!("{:011o}\0", data.len());
    copy_slice(&mut header, 124, size_oct.as_bytes());
    copy_slice(&mut header, 136, b"00000000000\0");
    copy_slice(&mut header, 148, b"        ");
    if let Some(slot) = header.get_mut(156) {
        *slot = typeflag;
    }
    copy_slice(&mut header, 157, linkname.as_bytes());
    copy_slice(&mut header, 257, b"ustar\0");
    copy_slice(&mut header, 263, b"00");
    let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    let chk_oct = format!("{checksum:06o}\0 ");
    copy_slice(&mut header, 148, chk_oct.as_bytes());

    writer
        .write_all(&header)
        .map_err(|e| format!("failed writing tar header: {e}"))?;
    if !data.is_empty() {
        writer
            .write_all(data)
            .map_err(|e| format!("failed writing tar body: {e}"))?;
        let rem = data.len() % 512;
        if rem != 0 {
            let pad = [0u8; 512];
            if let Some(slice) = pad.get(..512 - rem) {
                writer
                    .write_all(slice)
                    .map_err(|e| format!("failed writing tar padding: {e}"))?;
            }
        }
    }
    Ok(())
}

pub fn inspect_tar_gz(
    archive: &Path,
    required: &BTreeSet<String>,
    destination: Option<&Path>,
) -> Result<(), String> {
    let file = File::open(archive)
        .map_err(|e| format!("failed opening tar.gz {}: {e}", archive.display()))?;
    let mut dec = GzDecoder::new(file);
    let mut seen = BTreeSet::new();
    let mut member_count = 0usize;

    loop {
        let mut header = [0u8; 512];
        if !read_exact_or_eof(&mut dec, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let name = read_cstr(header.get(0..100).unwrap_or(&[]))?;
        let prefix = read_cstr(header.get(345..500).unwrap_or(&[]))?;
        let full_name = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let typeflag = header.get(156).copied().unwrap_or(0);
        let size = parse_tar_octal(header.get(124..136).unwrap_or(&[]))?;

        if !matches!(typeflag, b'0' | 0) || size == 0 || size > MAX_BINARY_BYTES {
            return Err(format!(
                "nonregular, empty, or oversized archive member: {full_name}"
            ));
        }
        if !is_safe_flat_member(&full_name) {
            return Err(format!(
                "unexpected archive entries in {}: {full_name}",
                archive.display()
            ));
        }
        member_count = member_count.saturating_add(1);
        seen.insert(full_name.clone());

        let size_usize = usize::try_from(size)
            .map_err(|_| format!("archive member size overflows usize: {full_name}"))?;
        let mut data = vec![0u8; size_usize];
        dec.read_exact(&mut data)
            .map_err(|e| format!("truncated tar member {full_name}: {e}"))?;
        let rem = size_usize % 512;
        if rem != 0 {
            let mut pad = [0u8; 512];
            if let Some(slice) = pad.get_mut(..512 - rem) {
                dec.read_exact(slice)
                    .map_err(|e| format!("truncated tar padding for {full_name}: {e}"))?;
            }
        }
        if let Some(dest_dir) = destination {
            fs::write(dest_dir.join(&full_name), &data)
                .map_err(|e| format!("failed extracting {full_name}: {e}"))?;
        }
    }

    if member_count != required.len() || &seen != required {
        return Err(format!(
            "unexpected archive entries in {}",
            archive.display()
        ));
    }
    Ok(())
}

pub fn write_zip(archive: &Path, entries: &[(&str, &Path)]) -> Result<(), String> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, src_path) in entries {
        let raw = fs::read(src_path)
            .map_err(|e| format!("failed reading {}: {e}", src_path.display()))?;
        let crc = crc32fast::hash(&raw);
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(&raw)
            .map_err(|e| format!("deflate write failed for {name}: {e}"))?;
        let compressed = encoder
            .finish()
            .map_err(|e| format!("deflate finish failed for {name}: {e}"))?;

        let local_offset = u32::try_from(out.len())
            .map_err(|_| format!("zip archive offset exceeds 4 GiB for {name}"))?;
        let comp_len = u32::try_from(compressed.len())
            .map_err(|_| format!("compressed size exceeds 4 GiB for {name}"))?;
        let raw_len = u32::try_from(raw.len())
            .map_err(|_| format!("uncompressed size exceeds 4 GiB for {name}"))?;
        let name_len =
            u16::try_from(name.len()).map_err(|_| format!("zip entry name too long: {name}"))?;

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // Deflate
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&compressed);

        // Central directory header (Unix regular file 0100755)
        let ext_attr: u32 = 0o100_755u32 << 16;
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&((3u16 << 8) | 0x0014_u16).to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&8u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&comp_len.to_le_bytes());
        central.extend_from_slice(&raw_len.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&ext_attr.to_le_bytes());
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }

    let cd_offset =
        u32::try_from(out.len()).map_err(|_| "zip central dir offset overflow".to_string())?;
    let cd_size =
        u32::try_from(central.len()).map_err(|_| "zip central dir size overflow".to_string())?;
    let count = u16::try_from(entries.len()).map_err(|_| "zip entry count overflow".to_string())?;
    out.extend_from_slice(&central);

    // End of central directory
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    let mut f = File::create(archive)
        .map_err(|e| format!("failed creating zip {}: {e}", archive.display()))?;
    f.write_all(&out)
        .map_err(|e| format!("failed writing zip {}: {e}", archive.display()))?;
    f.sync_all()
        .map_err(|e| format!("failed syncing zip {}: {e}", archive.display()))?;
    Ok(())
}

pub fn inspect_zip(
    archive: &Path,
    required: &BTreeSet<String>,
    destination: Option<&Path>,
) -> Result<(), String> {
    let bytes =
        fs::read(archive).map_err(|e| format!("failed reading zip {}: {e}", archive.display()))?;
    let eocd_pos = find_eocd(&bytes)
        .ok_or_else(|| format!("invalid zip archive (missing EOCD): {}", archive.display()))?;
    let total_entries = usize::from(read_u16(&bytes, eocd_pos + 10)?);
    let cd_size = usize::try_from(read_u32(&bytes, eocd_pos + 12)?)
        .map_err(|_| "zip cd_size overflow".to_string())?;
    let cd_offset = usize::try_from(read_u32(&bytes, eocd_pos + 16)?)
        .map_err(|_| "zip cd_offset overflow".to_string())?;
    if cd_offset.saturating_add(cd_size) > bytes.len() {
        return Err(format!(
            "corrupt zip central directory in {}",
            archive.display()
        ));
    }

    let mut pos = cd_offset;
    let mut seen = BTreeSet::new();
    let mut extracted: Vec<(String, Vec<u8>)> = Vec::new();

    for _ in 0..total_entries {
        if read_u32(&bytes, pos)? != 0x0201_4b50 {
            return Err(format!(
                "bad zip central directory header in {}",
                archive.display()
            ));
        }
        let method = read_u16(&bytes, pos + 10)?;
        let expected_crc = read_u32(&bytes, pos + 16)?;
        let comp_size = usize::try_from(read_u32(&bytes, pos + 20)?)
            .map_err(|_| "zip comp_size overflow".to_string())?;
        let raw_size = u64::from(read_u32(&bytes, pos + 24)?);
        let name_len = usize::from(read_u16(&bytes, pos + 28)?);
        let extra_len = usize::from(read_u16(&bytes, pos + 30)?);
        let comment_len = usize::from(read_u16(&bytes, pos + 32)?);
        let ext_attr = read_u32(&bytes, pos + 38)?;
        let local_offset = usize::try_from(read_u32(&bytes, pos + 42)?)
            .map_err(|_| "zip local_offset overflow".to_string())?;

        let name_bytes = bytes
            .get(pos + 46..pos + 46 + name_len)
            .ok_or_else(|| "truncated zip entry name".to_string())?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| "non-UTF8 zip entry name".to_string())?
            .to_string();
        pos = pos + 46 + name_len + extra_len + comment_len;

        let is_symlink = ((ext_attr >> 16) & 0o170_000) == 0o120_000;
        let is_dir = name.ends_with('/');
        if is_dir || is_symlink || raw_size == 0 || raw_size > MAX_BINARY_BYTES {
            return Err(format!(
                "nonregular, empty, or oversized archive member: {name}"
            ));
        }
        if !is_safe_flat_member(&name) {
            return Err(format!(
                "unexpected archive entries in {}: {name}",
                archive.display()
            ));
        }
        seen.insert(name.clone());

        if read_u32(&bytes, local_offset)? != 0x0403_4b50 {
            return Err(format!("bad zip local header for {name}"));
        }
        let l_name_len = usize::from(read_u16(&bytes, local_offset + 26)?);
        let l_extra_len = usize::from(read_u16(&bytes, local_offset + 28)?);
        let data_start = local_offset + 30 + l_name_len + l_extra_len;
        let comp_slice = bytes
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| format!("truncated zip payload for {name}"))?;

        let raw = match method {
            0 => comp_slice.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(comp_slice);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("failed inflating zip member {name}: {e}"))?;
                buf
            }
            other => {
                return Err(format!(
                    "unsupported zip compression method {other} for {name}"
                ));
            }
        };
        if u64::try_from(raw.len()).unwrap_or(u64::MAX) != raw_size
            || crc32fast::hash(&raw) != expected_crc
        {
            return Err(format!("corrupt zip member payload or CRC for {name}"));
        }
        if destination.is_some() {
            extracted.push((name, raw));
        }
    }

    if total_entries != required.len() || &seen != required {
        return Err(format!(
            "unexpected archive entries in {}",
            archive.display()
        ));
    }
    if let Some(dest_dir) = destination {
        for (name, data) in extracted {
            fs::write(dest_dir.join(&name), &data)
                .map_err(|e| format!("failed extracting {name}: {e}"))?;
        }
    }
    Ok(())
}

fn is_safe_flat_member(name: &str) -> bool {
    !name.is_empty() && !name.contains('/') && !name.contains('\\') && name != "." && name != ".."
}

fn copy_slice(dst: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(target) = dst.get_mut(offset..offset + src.len()) {
        target.copy_from_slice(src);
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        let Some(slice) = buf.get_mut(read_total..) else {
            break;
        };
        let n = reader
            .read(slice)
            .map_err(|e| format!("failed reading tar stream: {e}"))?;
        if n == 0 {
            if read_total == 0 {
                return Ok(false);
            }
            return Err("unexpected EOF inside tar header".to_string());
        }
        read_total += n;
    }
    Ok(true)
}

fn verify_tar_checksum(header: &[u8; 512]) -> Result<(), String> {
    let stored = parse_tar_octal(header.get(148..156).unwrap_or(&[]))?;
    let mut computed = 0u64;
    for (idx, &b) in header.iter().enumerate() {
        let val = if (148..156).contains(&idx) { b' ' } else { b };
        computed = computed.saturating_add(u64::from(val));
    }
    if stored != computed {
        return Err(format!(
            "tar header checksum mismatch: {stored} != {computed}"
        ));
    }
    Ok(())
}

fn read_cstr(slice: &[u8]) -> Result<String, String> {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let valid = slice.get(..end).unwrap_or(&[]);
    std::str::from_utf8(valid)
        .map(str::to_string)
        .map_err(|_| "non-UTF8 string in tar header".to_string())
}

fn parse_tar_octal(slice: &[u8]) -> Result<u64, String> {
    let text = read_cstr(slice)?;
    let trimmed = text.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8).map_err(|e| format!("invalid octal field '{trimmed}': {e}"))
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_pos = bytes.len().saturating_sub(22 + 65535);
    let mut i = bytes.len() - 22;
    loop {
        if bytes.get(i..i + 4) == Some(&0x0605_4b50u32.to_le_bytes()) {
            return Some(i);
        }
        if i == min_pos {
            return None;
        }
        i -= 1;
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| "unexpected EOF reading u16".to_string())?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| "slice conversion failed for u16".to_string())?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| "unexpected EOF reading u32".to_string())?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| "slice conversion failed for u32".to_string())?;
    Ok(u32::from_le_bytes(arr))
}
