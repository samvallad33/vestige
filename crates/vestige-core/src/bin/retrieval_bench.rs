use std::io::{self, BufRead, Write};
use vestige_core::retrieval::{self, RankRequest};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        let mut stderr = io::stderr();
        let _ = writeln!(stderr, "Usage: retrieval-bench [--worker]");
        let _ = writeln!(
            stderr,
            "Reads line-delimited JSON RankRequest from stdin and writes line-delimited JSON RankResponse to stdout."
        );
        return;
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<RankRequest>(trimmed) {
            Ok(req) => {
                let resp = retrieval::rank(&req);
                match serde_json::to_string(&resp) {
                    Ok(json) => {
                        let _ = writeln!(stdout, "{json}");
                    }
                    Err(err) => {
                        let err_msg = serde_json::to_string(&err.to_string())
                            .unwrap_or_else(|_| "\"serialization error\"".to_string());
                        let _ = writeln!(stdout, "{{\"error\":{err_msg}}}");
                    }
                }
                let _ = stdout.flush();
            }
            Err(e) => {
                let err_msg = serde_json::to_string(&e.to_string())
                    .unwrap_or_else(|_| "\"invalid request\"".to_string());
                let _ = writeln!(stdout, "{{\"error\":{err_msg}}}");
                let _ = stdout.flush();
            }
        }
    }
}
