use std::net::{IpAddr, Ipv4Addr};
use std::str::FromStr;

fn is_imds_ipv4(ip: Ipv4Addr) -> bool {
    // Cloud metadata IMDS link-local range 169.254.0.0/16 (AWS/GCP/Azure/DigitalOcean/ECS).
    ip.is_link_local()
}

fn parse_noncanonical_ipv4(host: &str) -> Option<Ipv4Addr> {
    if !host.is_empty() && host.chars().all(|ch| ch.is_ascii_digit()) {
        return host.parse::<u32>().ok().map(Ipv4Addr::from);
    }
    if let Some(hex_body) = host.strip_prefix("0x")
        && !hex_body.is_empty()
        && hex_body.chars().all(|ch| ch.is_ascii_hexdigit())
    {
        return u32::from_str_radix(hex_body, 16).ok().map(Ipv4Addr::from);
    }
    let parts: Vec<&str> = host.split('.').collect();
    if !(2..=4).contains(&parts.len()) {
        return None;
    }
    let mut vals = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let val = if let Some(hb) = part.strip_prefix("0x") {
            u32::from_str_radix(hb, 16).ok()?
        } else if part.starts_with('0') && part.len() > 1 {
            u32::from_str_radix(part, 8).ok()?
        } else {
            part.parse::<u32>().ok()?
        };
        vals.push(val);
    }
    match vals.as_slice() {
        [a, b] if *a <= 255 && *b <= 0xFF_FFFF => Some(Ipv4Addr::from((*a << 24) | *b)),
        [a, b, c] if *a <= 255 && *b <= 255 && *c <= 0xFFFF => {
            Some(Ipv4Addr::from((*a << 24) | (*b << 16) | *c))
        }
        [a, b, c, d] if *a <= 255 && *b <= 255 && *c <= 255 && *d <= 255 => Some(Ipv4Addr::new(
            u8::try_from(*a).ok()?,
            u8::try_from(*b).ok()?,
            u8::try_from(*c).ok()?,
            u8::try_from(*d).ok()?,
        )),
        _ => None,
    }
}

/// IPv4 addresses that a translator or tunnel would reach through this IPv6 address:
/// NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), 6to4 (`2002::/16`) and `::a.b.c.d`.
fn embedded_ipv4(v6: std::net::Ipv6Addr) -> [Option<Ipv4Addr>; 2] {
    let o = v6.octets();
    let tail = Ipv4Addr::new(o[12], o[13], o[14], o[15]);
    match v6.segments() {
        [0x0064, 0xff9b, 0, 0, 0, 0, _, _] | [0, 0, 0, 0, 0, 0, _, _] => [Some(tail), None],
        // RFC 6052 /48 embedding skips the reserved octet 8.
        [0x0064, 0xff9b, 1, ..] => [Some(tail), Some(Ipv4Addr::new(o[6], o[7], o[9], o[10]))],
        [0x2002, ..] => [Some(Ipv4Addr::new(o[2], o[3], o[4], o[5])), None],
        _ => [None, None],
    }
}

pub(super) fn is_blocked_endpoint(addr: &str, port: u16) -> bool {
    let trimmed = addr.trim().trim_end_matches('.').to_ascii_lowercase();
    // Allow AF_UNIX domain sockets (`port == 0` with empty or filesystem socket path).
    if trimmed.is_empty() {
        return port != 0;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&trimmed);
    if matches!(
        unbracketed,
        "metadata.google.internal"
            | "metadata.goog"
            | "instance-data"
            | "instance-data.ec2.internal"
    ) || unbracketed.ends_with(".metadata.google.internal")
    {
        return true;
    }
    let ip_candidate = unbracketed.split('%').next().unwrap_or(unbracketed);
    if let Ok(ip) = IpAddr::from_str(ip_candidate) {
        return match ip {
            IpAddr::V4(v4) => is_imds_ipv4(v4),
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    return is_imds_ipv4(mapped);
                }
                // AWS EC2 IPv6 IMDS (`fd00:ec2::254`) and link-local IMDS (`fe80::a9fe:a9fe`).
                let segs = v6.segments();
                segs == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254]
                    || segs == [0xfe80, 0, 0, 0, 0, 0, 0xa9fe, 0xa9fe]
                    || embedded_ipv4(v6).into_iter().flatten().any(is_imds_ipv4)
            }
        };
    }
    if let Some(alt_v4) = parse_noncanonical_ipv4(unbracketed) {
        return is_imds_ipv4(alt_v4);
    }
    let looks_numeric_ipv4 = !unbracketed.is_empty()
        && unbracketed
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'.' || b == b'x');
    if looks_numeric_ipv4 {
        // Fail closed on malformed numeric/octal/hex IPv4 literals.
        return true;
    }
    false
}
