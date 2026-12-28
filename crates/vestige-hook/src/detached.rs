//! Starts the Vestige server from a hook, so that the server holds nothing of the hook's.
//!
//! A harness reads a hook's output until every copy of the pipe is closed. The server outlives the
//! hook, so a copy left in the server keeps the harness waiting for as long as the server runs, past
//! the hook's own timeout. On Unix, null standard streams are enough. On Windows,
//! `std::process::Command` hands the child every inheritable handle the parent has, the harness's
//! pipe among them, whatever the child's own streams are; here the server is created with handle
//! inheritance off.

use std::io;
use std::path::Path;

/// Starts `vestige-mcp --daemon` on `data_dir` and leaves it running.
#[cfg(not(windows))]
pub fn spawn_server(bin: &Path, data_dir: &Path) -> io::Result<()> {
    use std::process::{Command, Stdio};

    Command::new(bin)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
}

/// Starts `vestige-mcp --daemon` on `data_dir` and leaves it running.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "CreateProcessW with handle inheritance off; Command::inherit_handles is not stable in Rust 1.100"
)]
pub fn spawn_server(bin: &Path, data_dir: &Path) -> io::Result<()> {
    use windows_sys::Win32::Foundation::{CloseHandle, FALSE};
    use windows_sys::Win32::System::Threading::{
        CREATE_NEW_PROCESS_GROUP, CreateProcessW, DETACHED_PROCESS, PROCESS_INFORMATION,
        STARTF_USESTDHANDLES, STARTUPINFOW,
    };

    let program = find_program(bin)?;
    let mut line = Vec::new();
    push_quoted(&mut line, &program)?;
    line.extend(" --data-dir ".encode_utf16());
    push_quoted(&mut line, data_dir)?;
    line.extend(" --daemon\0".encode_utf16());
    let mut program_wide = wide(&program)?;
    program_wide.push(0);

    // The standard handles stay null: the server has no console and no one reads its streams.
    let startup = STARTUPINFOW {
        cb: u32::try_from(size_of::<STARTUPINFOW>()).map_err(io::Error::other)?,
        dwFlags: STARTF_USESTDHANDLES,
        ..Default::default()
    };
    let mut process = PROCESS_INFORMATION::default();

    // SAFETY: both strings end in a zero and outlive the call, `line` is writable as the call
    // requires, and the two structures are initialized and live on this stack frame.
    let created = unsafe {
        CreateProcessW(
            program_wide.as_ptr(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            FALSE,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            std::ptr::null(),
            std::ptr::null(),
            &raw const startup,
            &raw mut process,
        )
    };
    if created == FALSE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: CreateProcessW succeeded, so hThread is a valid open handle closed once here.
    unsafe {
        CloseHandle(process.hThread);
    }
    // SAFETY: CreateProcessW succeeded, so hProcess is a valid open handle closed once here.
    unsafe {
        CloseHandle(process.hProcess);
    }
    Ok(())
}

/// The program's file. A bare name is looked up on PATH only: never in the current directory, which is
/// the agent's working folder.
#[cfg(windows)]
fn find_program(bin: &Path) -> io::Result<std::path::PathBuf> {
    if bin.is_absolute() {
        return Ok(bin.to_path_buf());
    }
    if bin.components().count() > 1 {
        return std::path::absolute(bin);
    }
    std::env::var_os("PATH")
        .iter()
        .flat_map(std::env::split_paths)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(bin))
        .find(|file| file.is_file())
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "program not found on PATH"))
}

/// A path as UTF-16, without a closing zero. A path that holds a zero or a quote is refused: neither
/// can be in a Windows file name, and either would change the command line.
#[cfg(windows)]
fn wide(path: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;

    let units: Vec<u16> = path.as_os_str().encode_wide().collect();
    if units
        .iter()
        .any(|&unit| unit == 0 || unit == u16::from(b'"'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path holds a zero or a quote",
        ));
    }
    Ok(units)
}

/// Appends a path as one quoted argument. Backslashes before the closing quote are doubled, or the last
/// would escape it.
#[cfg(windows)]
fn push_quoted(line: &mut Vec<u16>, path: &Path) -> io::Result<()> {
    let units = wide(path)?;
    let trailing = units
        .iter()
        .rev()
        .take_while(|&&unit| unit == u16::from(b'\\'))
        .count();
    line.push(u16::from(b'"'));
    line.extend_from_slice(&units);
    line.extend(std::iter::repeat_n(u16::from(b'\\'), trailing));
    line.push(u16::from(b'"'));
    Ok(())
}
