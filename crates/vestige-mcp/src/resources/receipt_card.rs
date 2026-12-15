//! Self-contained MCP App receipt card (`ui://vestige/receipt/{id}`) — SEP-1865.

use std::sync::Arc;

use vestige_core::{Receipt, Storage};

pub const MIME_TYPE: &str = "text/html;profile=mcp-app";
pub const URI_TEMPLATE: &str = "ui://vestige/receipt/{id}";
const URI_PREFIX: &str = "ui://vestige/receipt/";

pub fn resource_uri(receipt_id: &str) -> String {
    format!("{URI_PREFIX}{receipt_id}")
}

pub fn parse_uri(uri: &str) -> Option<&str> {
    let id = uri.strip_prefix(URI_PREFIX)?;
    (!id.is_empty() && !id.contains('/') && !id.contains("..")).then_some(id)
}

#[allow(
    clippy::unused_async,
    reason = "MCP resource handler awaited by server::read_resource"
)]
pub async fn read(storage: &Arc<Storage>, uri: &str) -> Result<String, String> {
    let id = parse_uri(uri).ok_or_else(|| format!("Unknown resource scheme: {uri}"))?;
    let receipt = storage
        .get_receipt(id)
        .map_err(|error| format!("receipt lookup failed: {error}"))?
        .ok_or_else(|| format!("Resource not found: {uri}"))?;
    Ok(render_html(&receipt))
}

fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_html(receipt: &Receipt) -> String {
    use std::fmt::Write as _;

    let trust_pct = format!(
        "{:.0}",
        (receipt.trust_floor.clamp(0.0, 1.0) * 100.0).round()
    );
    let trust_floor = format!("{:.2}", receipt.trust_floor);
    let (risk_label, risk_class) = match receipt.decay_risk {
        vestige_core::DecayRisk::Low => ("low", "ok"),
        vestige_core::DecayRisk::Medium => ("medium", "mid"),
        vestige_core::DecayRisk::High => ("high", "bad"),
    };

    let mut body = String::with_capacity(4096);
    if receipt.retrieved.is_empty() {
        body.push_str("<p class=\"empty\">No memories informed this answer.</p>");
    } else {
        let _ = write!(
            body,
            "<h2>Retrieved <span class=\"count\">{}</span></h2><ol class=\"ids\">",
            receipt.retrieved.len()
        );
        for id in &receipt.retrieved {
            let _ = write!(body, "<li><code>{}</code></li>", escape(id));
        }
        body.push_str("</ol>");
    }

    let _ = write!(
        body,
        "<h2>Suppressed <span class=\"count\">{}</span></h2>",
        receipt.suppressed.len()
    );
    if receipt.suppressed.is_empty() {
        body.push_str("<p class=\"empty\">Nothing was withheld.</p>");
    } else {
        body.push_str("<ul class=\"suppressed\">");
        for entry in &receipt.suppressed {
            let _ = write!(
                body,
                "<li><code>{}</code><span class=\"reason\">{}</span></li>",
                escape(&entry.id),
                escape(entry.reason.as_str()),
            );
        }
        body.push_str("</ul>");
    }

    body.push_str("<h2>Activation path</h2>");
    if receipt.activation_path.is_empty() {
        body.push_str("<p class=\"empty\">No multi-hop path (direct retrieval).</p>");
    } else {
        body.push_str("<ol class=\"path\">");
        for hop in &receipt.activation_path {
            let _ = write!(body, "<li><code>{}</code></li>", escape(hop));
        }
        body.push_str("</ol>");
    }

    if !receipt.mutations.is_empty() {
        body.push_str("<h2>Mutations</h2><ul class=\"mutations\">");
        for mutation in &receipt.mutations {
            let _ = write!(
                body,
                "<li><code>{}</code> {}</li>",
                escape(&mutation.id),
                escape(&mutation.kind),
            );
        }
        body.push_str("</ul>");
    }

    let receipt_id = escape(&receipt.receipt_id);
    let version = env!("CARGO_PKG_VERSION");
    format!(
        concat!(
            "<!DOCTYPE html>\n",
            "<html lang=\"en\">\n<head>\n",
            "<meta charset=\"utf-8\">\n",
            "<meta http-equiv=\"Content-Security-Policy\" ",
            "content=\"default-src 'none'; style-src 'unsafe-inline'\">\n",
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n",
            "<title>Retrieval receipt {receipt_id}</title>\n",
            "<style>\n",
            ":root {{ color-scheme: light dark; }}\n",
            "* {{ box-sizing: border-box; }}\n",
            "body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;",
            " margin: 0; padding: 16px; font-size: 14px; line-height: 1.45;",
            " background: Canvas; color: CanvasText; }}\n",
            "header {{ display: flex; flex-wrap: wrap; align-items: baseline;",
            " gap: 8px; border-bottom: 1px solid color-mix(in srgb, CanvasText 15%, transparent);",
            " padding-bottom: 10px; margin-bottom: 14px; }}\n",
            "h1 {{ font-size: 15px; margin: 0; }}\n",
            "code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace;",
            " font-size: 12px; background: color-mix(in srgb, CanvasText 8%, transparent);",
            " padding: 1px 5px; border-radius: 4px; }}\n",
            "h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;",
            " margin: 16px 0 6px; opacity: 0.75; }}\n",
            ".count {{ opacity: 0.6; text-transform: none; letter-spacing: 0; }}\n",
            ".badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px;",
            " border: 1px solid; }}\n",
            ".badge.ok {{ color: #1a7f37; border-color: #1a7f37; }}\n",
            ".badge.mid {{ color: #9a6700; border-color: #9a6700; }}\n",
            ".badge.bad {{ color: #cf222e; border-color: #cf222e; }}\n",
            "@media (prefers-color-scheme: dark) {{\n",
            " .badge.ok {{ color: #3fb950; border-color: #3fb950; }}\n",
            " .badge.mid {{ color: #d29922; border-color: #d29922; }}\n",
            " .badge.bad {{ color: #f85149; border-color: #f85149; }}\n",
            "}}\n",
            ".trustbar {{ height: 6px; border-radius: 3px; margin-top: 8px;",
            " background: color-mix(in srgb, CanvasText 12%, transparent); overflow: hidden; }}\n",
            ".trustbar > div {{ height: 100%; border-radius: 3px; }}\n",
            ".trustbar.ok > div {{ background: #1a7f37; }}\n",
            ".trustbar.mid > div {{ background: #9a6700; }}\n",
            ".trustbar.bad > div {{ background: #cf222e; }}\n",
            "ol, ul {{ margin: 4px 0; padding-left: 22px; }}\n",
            "li {{ margin: 3px 0; }}\n",
            ".reason {{ opacity: 0.7; margin-left: 8px; font-size: 12px; }}\n",
            ".empty {{ opacity: 0.6; font-style: italic; margin: 4px 0; }}\n",
            "footer {{ margin-top: 18px; padding-top: 10px;",
            " border-top: 1px solid color-mix(in srgb, CanvasText 15%, transparent);",
            " font-size: 11px; opacity: 0.65; }}\n",
            "</style>\n</head>\n<body>\n",
            "<header><h1>Retrieval receipt</h1>",
            "<code>{receipt_id}</code>",
            "<span class=\"badge {risk_class}\">decay risk: {risk_label}</span></header>\n",
            "<h2>Trust floor</h2>",
            "<div><strong>{trust_floor}</strong> <span class=\"count\">/ 1.00 \
             — the weakest link the answer rests on</span></div>",
            "<div class=\"trustbar {risk_class}\"><div style=\"width: {trust_pct}%\"></div></div>\n",
            "{body}\n",
            "<footer>Rendered server-side by vestige {version} from the persisted receipt. \
             No network access; no memory content beyond the receipt itself.</footer>\n",
            "</body>\n</html>\n",
        ),
        receipt_id = receipt_id,
        risk_class = risk_class,
        risk_label = risk_label,
        trust_floor = trust_floor,
        trust_pct = trust_pct,
        body = body,
        version = version,
    )
}
