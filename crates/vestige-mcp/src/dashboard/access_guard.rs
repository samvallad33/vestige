use super::{
    Arc, AtomicU16, HeaderMap, IntoResponse, Method, Next, OnceLock, Ordering, Request, Response,
    SocketAddr, State, StatusCode, header,
};

pub(super) fn is_ephemeral_loopback_host(host: &str) -> bool {
    if host == "[::1]" {
        return true;
    }
    for prefix in ["127.0.0.1:", "localhost:", "[::1]:"] {
        if let Some(port_str) = host.strip_prefix(prefix)
            && let Ok(p) = port_str.parse::<u16>()
            && p > 0
        {
            return true;
        }
    }
    false
}

pub(super) fn is_ephemeral_loopback_origin(origin: &str) -> bool {
    origin
        .strip_prefix("http://")
        .is_some_and(is_ephemeral_loopback_host)
}

#[derive(Clone)]
pub struct AccessGuard {
    pub(super) port: u16,
    pub(super) hosts: Arc<[String]>,
    pub(super) origins: Arc<[String]>,
    pub(super) token: Arc<OnceLock<Option<String>>>,
}

impl AccessGuard {
    pub(super) fn new(port: u16) -> Self {
        let mut names = vec![("127.0.0.1", port), ("localhost", port), ("[::1]", port)];
        if cfg!(debug_assertions) {
            names.extend([("127.0.0.1", 5173), ("localhost", 5173), ("[::1]", 5173)]);
        }
        let mut hosts: Vec<String> = names.iter().map(|(n, p)| format!("{n}:{p}")).collect();
        hosts.push("[::1]".to_string());
        if port == 80 {
            hosts.extend(["127.0.0.1".to_string(), "localhost".to_string()]);
        }
        let mut origins: Vec<String> = names
            .iter()
            .map(|(n, p)| format!("http://{n}:{p}"))
            .collect();
        origins.push("http://[::1]".to_string());
        Self {
            port,
            hosts: hosts.into(),
            origins: origins.into(),
            token: Arc::new(OnceLock::new()),
        }
    }

    pub fn with_token(port: u16, token: Option<&str>) -> Self {
        let guard = Self::new(port);
        let _ = guard.token.set(token.map(str::to_string));
        guard
    }

    pub(super) fn token(&self) -> Option<&str> {
        self.token
            .get_or_init(crate::protocol::auth::read_auth_token)
            .as_deref()
    }

    pub(super) fn allows_host(&self, host: &str) -> bool {
        self.hosts.contains(&host.to_string())
            || (self.port == 0 && is_ephemeral_loopback_host(host))
    }

    pub(super) fn allows_origin(&self, origin: &str) -> bool {
        self.origins.contains(&origin.to_string())
            || (self.port == 0 && is_ephemeral_loopback_origin(origin))
    }

    pub(super) fn check(
        &self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
    ) -> Result<(), Refusal> {
        let host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_ascii_lowercase);
        if !host.as_deref().is_some_and(|h| self.allows_host(h)) {
            let port = self.port;
            return Err(Refusal::forbidden(
                "forbidden_host",
                format!(
                    "this dashboard answers only to 127.0.0.1:{port}, localhost:{port}, and [::1]:{port}"
                ),
            ));
        }

        let origin = match headers.get(header::ORIGIN) {
            None => None,
            Some(value) => {
                let origin = value.to_str().map(str::to_ascii_lowercase);
                if !origin.as_deref().is_ok_and(|o| self.allows_origin(o)) {
                    return Err(Refusal::forbidden(
                        "forbidden_origin",
                        "only the dashboard's own page may call this API".to_string(),
                    ));
                }
                origin.ok()
            }
        };

        let safe = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
        let path_low = path.to_ascii_lowercase();
        let is_public_health = safe && path_low == "/api/health";
        let is_ws = path_low == "/ws" || path_low == "/api/observatory/ws";
        let is_api_or_ws = path_low.starts_with("/api/") || is_ws;
        let require_read_auth = std::env::var("VESTIGE_DASHBOARD_REQUIRE_READ_AUTH")
            .ok()
            .as_deref()
            == Some("1");
        let fetch_site = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok());
        if !safe && matches!(fetch_site, Some(fs) if fs != "same-origin" && fs != "none") {
            return Err(Refusal::forbidden(
                "forbidden_cross_site",
                "mutating requests with Sec-Fetch-Site must be same-origin".to_string(),
            ));
        }
        if matches!(fetch_site, Some("cross-site"))
            || (matches!(fetch_site, Some("same-site")) && origin.is_none())
        {
            let navigation = safe
                && !is_api_or_ws
                && headers.get("sec-fetch-mode").and_then(|v| v.to_str().ok()) == Some("navigate");
            if !navigation {
                return Err(Refusal::forbidden(
                    "forbidden_cross_site",
                    "a page on another site cannot load this dashboard's data".to_string(),
                ));
            }
        }

        let how = "API, WebSocket, and mutating dashboard requests must carry Authorization: Bearer <token> (VESTIGE_AUTH_TOKEN, else the auth_token file beside this process's data directory)";
        let same_origin_ws = is_ws && origin.is_some() && !require_read_auth;
        if is_public_health
            || same_origin_ws
            || (safe && !is_ws && (!is_api_or_ws || !require_read_auth))
        {
            return Ok(());
        }
        if !headers.contains_key(header::AUTHORIZATION) {
            return Err(Refusal {
                status: StatusCode::UNAUTHORIZED,
                code: "auth_required",
                message: how.to_string(),
            });
        }
        let Some(expected) = self.token() else {
            return Err(Refusal {
                status: StatusCode::UNAUTHORIZED,
                code: "auth_required",
                message: format!("no token is configured: {how}"),
            });
        };
        crate::protocol::http::validate_auth(headers, expected).map_err(|(status, why)| Refusal {
            status,
            code: if status == StatusCode::UNAUTHORIZED {
                "auth_required"
            } else {
                "auth_invalid"
            },
            message: format!("{why}: {how}"),
        })
    }
}

pub(super) struct Refusal {
    pub(super) status: StatusCode,
    pub(super) code: &'static str,
    pub(super) message: String,
}

impl Refusal {
    pub(super) fn forbidden(code: &'static str, message: String) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code,
            message,
        }
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": format!("{}: {}", self.code, self.message),
            "code": self.code,
        });
        (self.status, axum::Json(body)).into_response()
    }
}

pub(super) async fn guard_access(
    State(guard): State<AccessGuard>,
    request: Request,
    next: Next,
) -> Response {
    match guard.check(request.method(), request.uri().path(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(refusal) => {
            tracing::debug!(
                method = %request.method(),
                path = request.uri().path(),
                code = refusal.code,
                "dashboard refused a request"
            );
            refusal.into_response()
        }
    }
}

pub static SERVING_PORT: AtomicU16 = AtomicU16::new(0);

/// Returns the live TCP port currently bound by the dashboard HTTP server, or `0` if inactive.
#[must_use]
pub fn serving_port() -> u16 {
    SERVING_PORT.load(Ordering::Relaxed)
}

pub(super) async fn bind_loopback_listeners(
    port: u16,
) -> std::io::Result<(
    tokio::net::TcpListener,
    Option<tokio::net::TcpListener>,
    u16,
)> {
    let v4_addr = SocketAddr::from(([127, 0, 0, 1], port));
    let v4_listener = tokio::net::TcpListener::bind(v4_addr).await?;
    let actual_port = v4_listener.local_addr()?.port();
    let v6_addr = SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], actual_port));
    let v6_listener = tokio::net::TcpListener::bind(v6_addr).await.ok();
    Ok((v4_listener, v6_listener, actual_port))
}
