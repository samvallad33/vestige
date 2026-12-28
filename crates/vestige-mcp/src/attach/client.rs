use super::{
    AsyncBufReadExt, AsyncWriteExt, BufReader, Duration, Endpoint, HANDSHAKE_TIMEOUT, HELLO,
    HashMap, Lines, Path, ReadHalf, Value, WELCOME, WriteHalf, connect, json, new_token,
    read_commit_receipt_token, read_control_token, read_endpoint, read_handshake_line,
    read_hook_token, read_owner_ingest_token,
};

pub struct Attachment {
    pub(super) lines: Lines<BufReader<ReadHalf>>,
    pub(super) writer: WriteHalf,
    pub owner_pid: u32,
}

pub(super) fn authenticated_owner_pid(endpoint: &Endpoint, welcome: &str) -> Option<u32> {
    let rest = welcome.strip_prefix(WELCOME)?.strip_prefix(' ')?;
    let pid = rest.split_whitespace().next()?.parse().ok()?;
    (pid == endpoint.pid).then_some(pid)
}

pub(super) async fn greet(
    data_dir: &Path,
    request: &str,
    answer_within: Duration,
) -> Option<(BufReader<ReadHalf>, WriteHalf, String, Endpoint)> {
    let endpoint = read_endpoint(data_dir)?;
    let (read, mut writer) = tokio::time::timeout(HANDSHAKE_TIMEOUT, connect(data_dir, &endpoint))
        .await
        .ok()?
        .ok()?;
    let hello = format!("{HELLO} {}{request}\n", endpoint.token);
    let (reader, writer, answer) = tokio::time::timeout(answer_within, async move {
        writer.write_all(hello.as_bytes()).await.ok()?;
        writer.flush().await.ok()?;
        let mut reader = BufReader::new(read);
        let answer = read_handshake_line(&mut reader, answer_within).await?;
        Some((reader, writer, answer))
    })
    .await
    .ok()??;
    Some((reader, writer, answer, endpoint))
}

pub(super) async fn attach_with_request(data_dir: &Path, request: &str) -> Option<Attachment> {
    let (reader, writer, welcome, endpoint) = greet(data_dir, request, HANDSHAKE_TIMEOUT).await?;
    let owner_pid = authenticated_owner_pid(&endpoint, &welcome)?;
    Some(Attachment {
        lines: reader.lines(),
        writer,
        owner_pid,
    })
}

pub async fn attach(data_dir: &Path) -> Option<Attachment> {
    attach_with_request(data_dir, "").await
}

pub async fn attach_hook_scoped(data_dir: &Path) -> Option<Attachment> {
    let hook = read_hook_token(data_dir)?;
    attach_with_request(data_dir, &format!(" hook {hook}")).await
}

pub async fn attach_owner_ingest(data_dir: &Path) -> Option<Attachment> {
    let owner = read_owner_ingest_token(data_dir)?;
    attach_with_request(data_dir, &format!(" owner_ingest {owner}")).await
}

pub async fn attach_commit_receipt(data_dir: &Path) -> Option<Attachment> {
    let commit = read_commit_receipt_token(data_dir)?;
    attach_with_request(data_dir, &format!(" commit_receipt {commit}")).await
}

pub async fn attach_control(data_dir: &Path) -> Option<Attachment> {
    let ctrl = read_control_token(data_dir)?;
    attach_with_request(data_dir, &format!(" control {ctrl}")).await
}

pub(super) struct ClientSession {
    pub(super) initialize: Option<Value>,
    pub(super) initialize_answered: bool,
    pub(super) initialized: bool,
    pub(super) in_flight: HashMap<String, Value>,
    pub(super) replay_id: Value,
}

impl ClientSession {
    pub(super) fn new() -> Self {
        let nonce =
            new_token().map_or_default(|token| token.get(..16).unwrap_or(&token).to_string());
        Self {
            initialize: None,
            initialize_answered: false,
            initialized: false,
            in_flight: HashMap::new(),
            replay_id: Value::String(format!(
                "vestige-attach-replay-{}-{nonce}",
                std::process::id()
            )),
        }
    }

    pub(super) fn client_line(&mut self, line: &str) {
        let Ok(Value::Object(message)) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return;
        };
        match method {
            "initialize" => {
                self.initialize = Some(Value::Object(message));
                self.initialize_answered = false;
            }
            "notifications/initialized" => self.initialized = true,
            _ => {
                if let Some(id) = message.get("id").filter(|id| !id.is_null()) {
                    self.in_flight.insert(id.to_string(), id.clone());
                }
            }
        }
    }

    pub(super) fn owner_line(&mut self, line: &str) -> bool {
        let Ok(Value::Object(message)) = serde_json::from_str::<Value>(line) else {
            return true;
        };
        if message.contains_key("method") {
            return true;
        }
        let Some(id) = message.get("id") else {
            return true;
        };
        if *id == self.replay_id {
            return false;
        }
        if self
            .initialize
            .as_ref()
            .and_then(|init| init.get("id"))
            .is_some_and(|init_id| init_id == id)
        {
            self.initialize_answered = true;
        }
        self.in_flight.remove(&id.to_string());
        true
    }

    pub(super) fn abandon_in_flight(&mut self) -> Vec<String> {
        self.in_flight
            .drain()
            .map(|(_, id)| {
                let error = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32603,
                        "message": "The Vestige server this session was attached to stopped \
                                    before answering. The call may or may not have taken \
                                    effect; check before retrying it."
                    }
                });
                format!("{error}\n")
            })
            .collect()
    }

    pub(super) fn replay(&self) -> Vec<String> {
        let Some(init) = &self.initialize else {
            return Vec::new();
        };
        let mut init = init.clone();
        if self.initialize_answered
            && let Some(obj) = init.as_object_mut()
        {
            obj.insert("id".to_string(), self.replay_id.clone());
        }
        let mut lines = vec![format!("{init}\n")];
        if self.initialized {
            lines.push("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n".into());
        }
        lines
    }
}
