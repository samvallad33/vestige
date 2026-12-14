//! Compatibility shims for glibc >= 2.38 (`__isoc23_strto*`) and GCC 13 `CXXABI_1.3.15`
//! (`__cxa_call_terminate`) symbols imported by prebuilt static `libonnxruntime.a` on Linux/gnu,
//! allowing release binaries to run cleanly on Ubuntu 22.04 / Debian 12 / RHEL 9 (glibc 2.35).

#![allow(
    unsafe_code,
    reason = "Linux glibc 2.35 and CXXABI compatibility shims require extern C FFI and no_mangle"
)]

use std::os::raw::{c_char, c_int, c_long, c_longlong, c_ulong, c_ulonglong, c_void};

unsafe extern "C" {
    fn strtol(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> c_long;
    fn strtoll(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> c_longlong;
    fn strtoul(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> c_ulong;
    fn strtoull(nptr: *const c_char, endptr: *mut *mut c_char, base: c_int) -> c_ulonglong;
}

/// # Safety
/// Same pointer contract as `strtol(3)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __isoc23_strtol(
    nptr: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_long {
    // SAFETY: Forwards C string and endptr arguments verbatim under libc strto* contract.
    unsafe { strtol(nptr, endptr, base) }
}

/// # Safety
/// Same pointer contract as `strtoll(3)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __isoc23_strtoll(
    nptr: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_longlong {
    // SAFETY: Forwards C string and endptr arguments verbatim under libc strto* contract.
    unsafe { strtoll(nptr, endptr, base) }
}

/// # Safety
/// Same pointer contract as `strtoul(3)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __isoc23_strtoul(
    nptr: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_ulong {
    // SAFETY: Forwards C string and endptr arguments verbatim under libc strto* contract.
    unsafe { strtoul(nptr, endptr, base) }
}

/// # Safety
/// Same pointer contract as `strtoull(3)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __isoc23_strtoull(
    nptr: *const c_char,
    endptr: *mut *mut c_char,
    base: c_int,
) -> c_ulonglong {
    // SAFETY: Forwards C string and endptr arguments verbatim under libc strto* contract.
    unsafe { strtoull(nptr, endptr, base) }
}

#[unsafe(no_mangle)]
pub extern "C" fn __cxa_call_terminate(_exception: *mut c_void) -> ! {
    std::process::abort()
}
