use super::{
    File, HEADER_WIRE_SIZE, KEY_FILE, OpenOptions, Path, PathBuf, SEGMENT_MAGIC, SEGMENT_VERSION,
    Seek, SeekFrom, SegmentHeader, SigningKey, Site, StrataError, SyncPurpose, WRITER_PUB, Write,
    fs, io, sync,
};

pub(super) fn fill_random(buf: &mut [u8]) -> io::Result<()> {
    getrandom::fill(buf).map_err(|e| io::Error::other(e.to_string()))
}

pub(super) fn cut_file_to(file: &mut File, len: u64) -> io::Result<()> {
    file.set_len(len)?;
    file.seek(SeekFrom::Start(len))?;
    sync::sync_file(file, SyncPurpose::Segment)
}

pub(super) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut handle: &File = file;
        let resume = handle.stream_position()?;
        let mut done = 0usize;
        let read = loop {
            let Some(tail) = buf.get_mut(done..) else {
                break Ok(());
            };
            if tail.is_empty() {
                break Ok(());
            }
            match file.seek_read(tail, offset + done as u64) {
                Ok(0) => {
                    break Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "positioned read reached the end of the segment",
                    ));
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        handle.seek(SeekFrom::Start(resume))?;
        read
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::Read;
        let mut handle: &File = file;
        let resume = handle.stream_position()?;
        handle.seek(SeekFrom::Start(offset))?;
        let read = handle.read_exact(buf);
        handle.seek(SeekFrom::Start(resume))?;
        read
    }
}

pub(super) fn existing_log_has_writes(dir: &Path) -> Result<bool, StrataError> {
    if !dir.exists() {
        return Ok(false);
    }
    for (_, path) in list_segments(dir)? {
        if fs::metadata(&path)?.len() > HEADER_WIRE_SIZE as u64 {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn rename_with_windows_retry(src: &Path, dst: &Path) -> io::Result<()> {
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut last_err = None;
    for attempt in 0..=backoffs.len() {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::other("rename failed")))
}

pub(super) fn ensure_writer_pub_on_disk(dir: &Path, signing: &SigningKey) -> io::Result<()> {
    let pub_path = dir.join(WRITER_PUB);
    let pk_bytes = signing.verifying_key().to_bytes();
    if pub_path.exists() {
        return Ok(());
    }
    let tmp = dir.join(format!("{WRITER_PUB}.{}.tmp", std::process::id()));
    let mut f = File::create(&tmp)?;
    f.write_all(&pk_bytes)?;
    sync::sync_file(&f, SyncPurpose::Metadata)?;
    drop(f);
    rename_with_windows_retry(&tmp, &pub_path)?;
    sync::sync_dir(dir)
}

pub(super) fn load_or_create_key(
    dir: &Path,
    log_seed: Option<&[u8; 32]>,
    holding_lock: bool,
) -> Result<SigningKey, StrataError> {
    let path = dir.join(KEY_FILE);
    if path.exists() {
        let seed: [u8; 32] = fs::read(&path)?
            .try_into()
            .map_err(|_| StrataError::Corrupt(format!("{KEY_FILE} is not 32 bytes")))?;
        let sk = SigningKey::from_bytes(&seed);
        if holding_lock && !dir.join(WRITER_PUB).exists() {
            ensure_writer_pub_on_disk(dir, &sk)?;
        }
        return Ok(sk);
    }
    if existing_log_has_writes(dir)? {
        return Err(StrataError::Corrupt(
            "signing key missing for an existing log; refusing to mint a new key".into(),
        ));
    }
    let mut seed = [0u8; 32];
    match log_seed {
        Some(s) => seed.copy_from_slice(s),
        None => fill_random(&mut seed)?,
    }
    let tmp_path = dir.join(format!("{KEY_FILE}.tmp.{}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let sk = SigningKey::from_bytes(&seed);
    let write_tmp = sync::guard_space(Site::Key)
        .and_then(|()| opts.open(&tmp_path))
        .and_then(|mut f| {
            f.write_all(&seed)?;
            sync::sync_file(&f, SyncPurpose::Metadata)
        });
    if let Err(e) = write_tmp {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort rollback cleanup; original write error returned
        return Err(e.into());
    }
    if let Err(e) = rename_with_windows_retry(&tmp_path, &path) {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort rollback cleanup; original rename error returned
        return Err(e.into());
    }
    let post = sync::sync_dir(dir).and_then(|()| ensure_writer_pub_on_disk(dir, &sk));
    if let Err(e) = post {
        let _ = fs::remove_file(&path); // SILENT-OK: best-effort rollback cleanup; original error returned
        let _ = fs::remove_file(dir.join(WRITER_PUB)); // SILENT-OK: best-effort rollback cleanup; original error returned
        return Err(e.into());
    }
    Ok(sk)
}

pub(crate) fn is_storage_full(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    )
}

pub(crate) fn segment_filename(no: u32, id: &[u8; 16]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(32);
    for b in id {
        let _ = write!(hex, "{b:02x}"); // SILENT-OK: fmt::Write for String is infallible
    }
    format!("{no:08}-{hex}.seg")
}

/// All `NNNNNNNN-<uuid>.seg` files, sorted by number, numbering validated dense.
pub(crate) fn list_segments(dir: &Path) -> Result<Vec<(u32, PathBuf)>, StrataError> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let raw_name = entry.file_name();
        let name = raw_name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let Some(stem) = name.strip_suffix(".seg") else {
            continue;
        };
        let (num, hex) = stem
            .split_once('-')
            .ok_or_else(|| StrataError::Corrupt(format!("bad segment name: {name}")))?;
        if num.len() != 8
            || !num.bytes().all(|b| b.is_ascii_digit())
            || hex.len() != 32
            || !hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(StrataError::Corrupt(format!("bad segment name: {name}")));
        }
        let no: u32 = num
            .parse()
            .map_err(|_| StrataError::Corrupt(format!("segment number out of range: {name}")))?;
        out.push((no, entry.path()));
    }
    out.sort_by_key(|(no, _)| *no);
    for (i, (no, _)) in out.iter().enumerate() {
        if u32::try_from(i) != Ok(*no) {
            return Err(StrataError::Corrupt(format!(
                "segment numbering not dense: expected {i:08}, found {no:08}"
            )));
        }
    }
    Ok(out)
}

pub(super) fn seeded_segment_id(seed: &[u8; 32], no: u32) -> [u8; 16] {
    let hash = blake3::Hasher::new_derive_key("vestige strata segment id v1")
        .update(seed)
        .update(&no.to_be_bytes())
        .finalize();
    let mut id = [0u8; 16];
    if let Some(prefix) = hash.as_bytes().get(..16) {
        id.copy_from_slice(prefix);
    }
    id
}

pub(super) fn create_segment(
    dir: &Path,
    no: u32,
    prev_segment_hash: [u8; 32],
    seed: Option<&[u8; 32]>,
) -> Result<(PathBuf, SegmentHeader, File), StrataError> {
    let id = if let Some(seed) = seed {
        seeded_segment_id(seed, no)
    } else {
        let mut id = [0u8; 16];
        fill_random(&mut id)?;
        id
    };
    let header = SegmentHeader {
        magic: SEGMENT_MAGIC,
        version: SEGMENT_VERSION,
        segment_id: id,
        prev_segment_hash,
    };
    let path = dir.join(segment_filename(no, &id));
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    let wire = borsh::to_vec(&header)?;
    let written = sync::guard_space(Site::SegmentHeader)
        .and_then(|()| f.write_all(&wire))
        .and_then(|()| sync::sync_file(&f, SyncPurpose::Segment))
        .and_then(|()| sync::sync_dir(dir));
    if let Err(e) = written {
        drop(f);
        let _ = fs::remove_file(&path); // SILENT-OK: best-effort rollback cleanup; original write error returned
        return Err(e.into());
    }
    Ok((path, header, f))
}

pub(super) fn truncate_segment(path: &Path, len: u64) -> Result<(), StrataError> {
    let f = OpenOptions::new().read(true).write(true).open(path)?;
    f.set_len(len)?;
    sync::sync_file(&f, SyncPurpose::Segment)?;
    Ok(())
}

pub(crate) fn parse_header(bytes: &[u8]) -> Option<SegmentHeader> {
    let h: SegmentHeader = borsh::from_slice(bytes.get(..HEADER_WIRE_SIZE)?).ok()?; // SILENT-OK: callers fail closed on None
    (h.magic == SEGMENT_MAGIC && h.version == SEGMENT_VERSION).then_some(h)
}
