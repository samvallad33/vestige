//! Loopback HTTP GitHub Connector E2E Test.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::format_push_string,
    clippy::semicolon_if_nothing_returned,
    clippy::match_same_arms,
    reason = "feature-gated integration test harness"
)]
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use vestige_core::connectors::github::{GithubConfig, GithubConnector};
use vestige_core::connectors::{Connector, ConnectorError};

struct Response {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Response {
    fn json(status: u16, body: String) -> Self {
        Self {
            status,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body,
        }
    }

    fn with_header(mut self, k: &str, v: &str) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }
}

/// Minimal loopback HTTP server: one accept thread, one request per
/// connection, handler picks the response by request path. Records every
/// path it served so tests can assert exactly which calls were made.
struct MockApi {
    base_url: String,
    requests: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
}

type MockHandler = Arc<dyn Fn(&str, &str) -> Response + Send + Sync>;

impl MockApi {
    fn spawn(handler: MockHandler) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base_url = format!("http://127.0.0.1:{port}");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let reqs = requests.clone();
        let stop_flag = stop.clone();
        std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            while !stop_flag.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // macOS/BSD: accepted sockets inherit the
                        // listener's O_NONBLOCK; force blocking reads.
                        stream.set_nonblocking(false).unwrap();
                        let path = read_request_path(&mut stream);
                        reqs.lock().unwrap().push(path.clone());
                        let resp = handler(&path, &base_url);
                        write_response(&mut stream, &resp);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            requests,
            stop,
        }
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for MockApi {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn read_request_path(stream: &mut TcpStream) -> String {
    let mut buf = [0u8; 4096];
    let mut data = Vec::new();
    // GET requests carry no body; read once, then a bit more if needed.
    for _ in 0..3 {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                data.extend_from_slice(&buf[..n]);
                if data.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let head = String::from_utf8_lossy(&data);
    head.split_whitespace()
        .nth(1)
        .unwrap_or("<unread>")
        .to_string()
}

fn write_response(stream: &mut TcpStream, resp: &Response) {
    let reason = match resp.status {
        200 => "OK",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        _ => "Unknown",
    };
    let mut out = format!("HTTP/1.1 {} {}\r\n", resp.status, reason);
    for (k, v) in &resp.headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        resp.body.len()
    ));
    let _ = stream.write_all(out.as_bytes());
    let _ = stream.write_all(resp.body.as_bytes());
    let _ = stream.flush();
}

fn issue_json(number: u64, comments: u64, pr: bool) -> String {
    let mut issue = format!(
        r#"{{"number": {number}, "title": "Issue {number}", "body": "body {number}", "state": "open", "html_url": "https://github.com/o/r/issues/{number}", "updated_at": "2026-06-19T00:00:0{number}Z", "comments": {comments}, "labels": [], "user": {{"login": "octocat"}}"#
    );
    if pr {
        issue.push_str(r#", "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/1"}"#);
    }
    issue.push('}');
    issue
}

fn connector(base_url: &str) -> GithubConnector {
    GithubConnector::new(GithubConfig {
        owner: "o".to_string(),
        repo: "r".to_string(),
        token: None,
        api_root: Some(base_url.to_string()),
        max_comments: 50,
    })
    .unwrap()
}

#[tokio::test]
async fn pagination_follows_link_next_headers() {
    let api = MockApi::spawn(Arc::new(|path: &str, base: &str| {
        if path.contains("page=2") {
            Response::json(200, format!("[{}]", issue_json(2, 0, false)))
        } else {
            Response::json(200, format!("[{}]", issue_json(1, 0, false))).with_header(
                    "Link",
                    &format!(
                        r#"<{base}/repos/o/r/issues?state=all&sort=updated&direction=asc&per_page=100&page=2>; rel="next", <{base}/repos/o/r/issues?page=9>; rel="last""#
                    ),
                )
        }
    }));
    let conn = connector(&api.base_url);
    let first = conn.fetch_updated(None, None).await.unwrap();
    assert_eq!(first.records.len(), 1, "page 1");
    assert_eq!(first.records[0].envelope.source_id.as_deref(), Some("1"));
    let next = first.next_cursor.expect("Link rel=next must be followed");
    assert!(next.contains("page=2"));

    let second = conn.fetch_updated(None, Some(next)).await.unwrap();
    assert_eq!(second.records.len(), 1, "page 2");
    assert_eq!(second.records[0].envelope.source_id.as_deref(), Some("2"));
    assert!(second.next_cursor.is_none(), "no rel=next → exhausted");

    let reqs = api.requests();
    assert_eq!(reqs.len(), 2, "exactly one request per page");
    assert!(reqs[1].contains("page=2"), "the server's next url is used");
}

#[tokio::test]
async fn a_404_error_names_the_exact_failing_call() {
    let api = MockApi::spawn(Arc::new(|_path: &str, _base: &str| {
        Response::json(
            404,
            r#"{"message": "Not Found", "documentation_url": "x"}"#.into(),
        )
    }));
    let err = connector(&api.base_url)
        .fetch_updated(None, None)
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains(&format!("GET {}/repos/o/r/issues", api.base_url)),
        "error must name the failing call: {msg}"
    );
    assert!(
        msg.contains("404") && msg.contains("check owner/repo"),
        "error must carry status and the actionable hint: {msg}"
    );
    assert_eq!(api.requests().len(), 1);
}

#[tokio::test]
async fn secondary_rate_limit_403_with_retry_after_is_classified_rate_limited() {
    let api = MockApi::spawn(Arc::new(|_path: &str, _base: &str| {
        Response::json(
            403,
            r#"{"message": "You have exceeded a secondary rate limit"}"#.into(),
        )
        .with_header("Retry-After", "30")
        .with_header("x-ratelimit-remaining", "42")
    }));
    let err = connector(&api.base_url)
        .fetch_updated(None, None)
        .await
        .unwrap_err();
    match err {
        ConnectorError::RateLimited(Some(d)) => {
            assert_eq!(d.as_secs(), 30, "the server's Retry-After must be honored")
        }
        other => panic!("403 + Retry-After must be RateLimited, got: {other:?}"),
    }
}

#[tokio::test]
async fn comment_fetch_failure_retries_then_skips_without_aborting_the_page() {
    let api = MockApi::spawn(Arc::new(|path: &str, _base: &str| {
        if path.contains("/comments") {
            Response::json(500, r#"{"message": "boom"}"#.into())
        } else {
            Response::json(200, format!("[{}]", issue_json(1, 1, false)))
        }
    }));
    let conn = connector(&api.base_url);
    let page = conn.fetch_updated(None, None).await.unwrap();
    assert!(
        page.records.is_empty(),
        "the comment-less record must NOT be persisted with a corrupted hash"
    );
    assert_eq!(page.skipped.len(), 1);
    assert!(
        page.skipped[0].reason.contains("#1"),
        "the skip must name the issue: {:?}",
        page.skipped[0].reason
    );
    let comment_calls = api
        .requests()
        .iter()
        .filter(|p| p.contains("/comments"))
        .count();
    assert_eq!(comment_calls, 2, "exactly one retry before the skip");
}

#[tokio::test]
async fn comment_fetch_recovers_after_one_transient_failure() {
    // First comments request fails, the retry succeeds. The flag is a
    // one-shot: `swap(false)` makes exactly the first call fail.
    let failing = Arc::new(AtomicBool::new(true));
    let api = {
        let failing = failing.clone();
        MockApi::spawn(Arc::new(move |path: &str, _base: &str| {
            if path.contains("/comments") {
                if failing.swap(false, Ordering::SeqCst) {
                    Response::json(500, "{}".into())
                } else {
                    Response::json(
                        200,
                        r#"[{"id": 7, "body": "a comment", "user": {"login": "u"}}]"#.into(),
                    )
                }
            } else {
                Response::json(200, format!("[{}]", issue_json(1, 1, false)))
            }
        }))
    };
    let conn = connector(&api.base_url);
    let page = conn.fetch_updated(None, None).await.unwrap();
    assert_eq!(page.records.len(), 1, "retry succeeded -> record persists");
    assert!(page.records[0].content.contains("a comment"));
    assert_eq!(page.skipped.len(), 0);
}

#[tokio::test]
async fn pull_requests_are_dropped_and_never_fetch_comments() {
    let api = MockApi::spawn(Arc::new(|_path: &str, _base: &str| {
        Response::json(
            200,
            format!("[{}, {}]", issue_json(1, 0, true), issue_json(2, 0, false)),
        )
    }));
    let page = connector(&api.base_url)
        .fetch_updated(None, None)
        .await
        .unwrap();
    assert_eq!(page.records.len(), 1);
    assert_eq!(page.records[0].envelope.source_id.as_deref(), Some("2"));
    assert!(
        !api.requests().iter().any(|p| p.contains("/comments")),
        "PRs must not trigger comment fetches"
    );
}

#[tokio::test]
async fn a_connection_failure_names_the_failing_call() {
    // Bind a port, then drop the listener: nothing is listening.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let base = format!("http://127.0.0.1:{port}");
    let err = connector(&base)
        .fetch_updated(None, None)
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains(&format!("GET {base}/repos/o/r/issues")),
        "transport errors must name the exact call (reqwest 0.13 Display may \
             omit the url; our wrapper must not): {msg}"
    );
}
