"""Zero-config sync & async IPC / MCP stdio client for Vestige (3-tool agent surface)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

ALLOWED_AGENT_TOOLS = frozenset({"recall", "causal_walk", "remember"})


class VestigeError(RuntimeError):
    """Raised when the Vestige kernel returns an error or reason code."""


@dataclass(frozen=True)
class ProofReceipt:
    """Proof-carrying response wrapper returned by Vestige MCP tools."""

    node_id: Optional[str] = None
    receipt_id: Optional[str] = None
    canonical_hash: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)


def default_data_dir() -> Path:
    env_dir = os.environ.get("VESTIGE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    home = Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or "~").expanduser()
    if sys.platform == "win32":
        roaming = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        primary = roaming / "vestige" / "core" / "data"
    elif sys.platform == "darwin":
        primary = home / "Library" / "Application Support" / "com.vestige.core"
    else:
        xdg = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share"))
        primary = xdg / "vestige"
    legacy = home / ".vestige" / "store"
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


def default_reflex_socket(data_dir: Optional[Path] = None) -> Path:
    resolved = data_dir or default_data_dir()
    serve_sock = resolved / ".serve.sock"
    if serve_sock.exists():
        return serve_sock
    home = Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or "~").expanduser()
    return home / ".vestige" / "reflex.sock"


def _unwrap_mcp_result(res: dict[str, Any]) -> dict[str, Any]:
    if res.get("isError"):
        content = res.get("content", [])
        msg = (
            content[0].get("text")
            if isinstance(content, list) and content and isinstance(content[0], dict)
            else "Vestige MCP tool returned error"
        )
        raise VestigeError(str(msg))
    structured = res.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    content = res.get("content", [])
    if content and isinstance(content, list) and "text" in content[0]:
        try:
            return json.loads(content[0]["text"])
        except json.JSONDecodeError:
            return {"text": content[0]["text"]}
    return res


class VestigeClient:
    """Zero-config synchronous client for Vestige's 3-tool agent surface (`recall`, `causal_walk`, `remember`)."""

    def __init__(
        self,
        *,
        mcp_bin: Optional[str] = None,
        data_dir: Optional[Path] = None,
        socket_path: Optional[Path] = None,
        passport_token: Optional[str] = None,
        transport: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
    ) -> None:
        self.mcp_bin = mcp_bin or os.environ.get("VESTIGE_MCP_PATH") or "vestige-mcp"
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else default_data_dir()
        self._explicit_socket = socket_path is not None
        self.socket_path = socket_path or default_reflex_socket(self.data_dir)
        self.passport_token = passport_token or os.environ.get("VESTIGE_PASSPORT") or ""
        self._transport = transport
        self._proc: Optional[subprocess.Popen[str]] = None
        self._req_id = 0
        self._initialized = False

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _decorate_params(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        token = self.passport_token or os.environ.get("VESTIGE_PASSPORT") or ""
        if not token:
            return {"name": tool, "arguments": arguments}
        return {"name": tool, "arguments": arguments, "_meta": {"passportToken": token}}

    def _try_attach_call(self, tool: str, arguments: dict[str, Any]) -> Optional[dict[str, Any]]:
        ep_file = self.data_dir / ".serve.endpoint"
        if not ep_file.is_file():
            return None
        try:
            parts = ep_file.read_text(encoding="utf-8").strip().split()
            if len(parts) != 3:
                return None
            addr, token, pid_str = parts
            owner_pid = int(pid_str)
            if not token or owner_pid <= 0:
                return None
        except (OSError, ValueError):
            return None

        sock: Optional[socket.socket] = None
        try:
            if addr == "unix":
                if not hasattr(socket, "AF_UNIX"):
                    return None
                sock_path = self.data_dir / ".serve.sock"
                if not sock_path.exists():
                    return None
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect(str(sock_path))
            elif addr.startswith("pipe:"):
                return None
            else:
                port = int(addr)
                if port <= 0 or port > 65535:
                    return None
                sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)

            with sock:
                reader = sock.makefile("r", encoding="utf-8", newline="\n")
                sock.sendall(f"vestige-attach/1 {token}\n".encode("utf-8"))
                welcome = reader.readline().rstrip("\r\n")
                if welcome != f"vestige-attached/1 {owner_pid}":
                    return None
                init_id = self._next_id()
                call_id = self._next_id()
                batch = (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": init_id,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-06-18",
                                "capabilities": {},
                                "clientInfo": {"name": "vestige-client-py", "version": "7.2.1"},
                            },
                        }
                    )
                    + "\n"
                    + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                    + "\n"
                    + json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": call_id,
                            "method": "tools/call",
                            "params": self._decorate_params(tool, arguments),
                        }
                    )
                    + "\n"
                )
                sock.sendall(batch.encode("utf-8"))
                while True:
                    line = reader.readline()
                    if not line:
                        return None
                    msg = json.loads(line)
                    if msg.get("id") == call_id:
                        if "error" in msg:
                            err = msg["error"]
                            raise VestigeError(
                                err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            )
                        return _unwrap_mcp_result(msg.get("result", {}))
        except VestigeError:
            raise
        except socket.timeout as exc:
            if tool == "remember":
                raise VestigeError("attach-timeout during mutating remember call; refusing duplicate retry") from exc
            return None
        except (OSError, ValueError):
            return None

    def _ensure_stdio(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            env = dict(os.environ)
            if self.passport_token:
                env["VESTIGE_PASSPORT"] = self.passport_token
            cmd = [self.mcp_bin, "--data-dir", str(self.data_dir)]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self._initialized = False
        if not self._initialized:
            self._rpc_stdio(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "vestige-client-py", "version": "7.2.1"},
                },
            )
            if self._proc.stdin is not None:
                self._proc.stdin.write(
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
                )
                self._proc.stdin.flush()
            self._initialized = True
        return self._proc

    def _rpc_stdio(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise VestigeError("vestige-mcp stdio transport is not open")
        req = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        while True:
            line = proc.stdout.readline()
            if not line:
                raise VestigeError("vestige-mcp closed stdout unexpectedly")
            msg = json.loads(line)
            if "id" in msg:
                if "error" in msg:
                    raise VestigeError(msg["error"].get("message", str(msg["error"])))
                return msg.get("result", {})

    def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool not in ALLOWED_AGENT_TOOLS:
            raise VestigeError(
                f"TOOL_NOT_EXPOSED_TO_AGENT: '{tool}' is disabled; Vestige exposes strictly 'recall', 'causal_walk', and 'remember'."
            )
        if self._transport is not None:
            return self._transport(tool, arguments)

        attached = self._try_attach_call(tool, arguments)
        if attached is not None:
            return attached

        if self._explicit_socket and hasattr(socket, "AF_UNIX") and self.socket_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.connect(str(self.socket_path))
                    payload = json.dumps({"tool": tool, "arguments": arguments}) + "\n"
                    sock.sendall(payload.encode("utf-8"))
                    data = sock.recv(65536).decode("utf-8").strip()
                    if data:
                        return json.loads(data)
            except OSError:
                pass

        self._ensure_stdio()
        res = self._rpc_stdio("tools/call", self._decorate_params(tool, arguments))
        return _unwrap_mcp_result(res)

    def remember(
        self,
        content: str,
        *,
        node_type: str = "note",
        tags: Optional[list[str]] = None,
        repo_path: Optional[str] = None,
        files: Optional[list[str]] = None,
        symbols: Optional[list[str]] = None,
        links: Optional[list[Any]] = None,
        supersedes: Optional[list[str]] = None,
        closes: Optional[list[str]] = None,
        source: Optional[str] = None,
        source_url: Optional[str] = None,
        evidence: Optional[str] = None,
        implication: Optional[str] = None,
        decision_why: Optional[dict[str, Any]] = None,
        root_cause: Optional[str] = None,
        invariant: Optional[str] = None,
        rejected_alternatives: Optional[list[dict[str, str]]] = None,
        verification: Optional[str] = None,
        scope: str = "user",
    ) -> ProofReceipt:
        args: dict[str, Any] = {
            "action": "save",
            "content": content,
            "node_type": node_type,
            "scope": scope,
        }
        if tags:
            args["tags"] = tags
        if repo_path:
            args["repo_path"] = repo_path
        if files:
            args["files"] = files
        if symbols:
            args["symbols"] = symbols
        if links:
            args["links"] = links
        if supersedes:
            args["supersedes"] = supersedes
        if closes:
            args["closes"] = closes
        if source:
            args["source"] = source
        if source_url:
            args["source_url"] = source_url
        if evidence:
            args["evidence"] = evidence
        if implication:
            args["implication"] = implication
        if decision_why:
            args["decision_why"] = decision_why
        if root_cause:
            args["root_cause"] = root_cause
        if invariant:
            args["invariant"] = invariant
        if rejected_alternatives:
            args["rejected_alternatives"] = rejected_alternatives
        if verification:
            args["verification"] = verification
        res = self.call_tool("remember", args)
        return ProofReceipt(
            node_id=res.get("nodeId") or res.get("id"),
            receipt_id=res.get("receiptId"),
            canonical_hash=res.get("canonicalHash"),
            raw=res,
        )

    def recall(
        self,
        handle: Optional[str] = None,
        *,
        id: Optional[str] = None,
        query: Optional[str] = None,
        file: Optional[str] = None,
        limit: int = 10,
        scope: str = "user",
        detail_level: Optional[str] = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"limit": limit, "scope": scope}
        if handle is not None:
            args["handle"] = handle
        elif file is not None and id is None and query is None:
            clean = str(file).removeprefix("file:").replace("\\", "/").removeprefix("./")
            args["handle"] = f"file:{clean}"
            args["file"] = file
        if id is not None:
            args["id"] = id
        if query is not None:
            args["query"] = query
        if file is not None and "file" not in args:
            args["file"] = file
        if detail_level is not None:
            args["detail_level"] = detail_level
        return self.call_tool("recall", args)

    def causal_walk(
        self,
        from_handle: Optional[str] = None,
        *,
        action: str = "walk",
        targets: Optional[list[str]] = None,
        repo_path: Optional[str] = None,
        commit: Optional[str] = None,
        receipt_id: Optional[str] = None,
        out: Optional[str] = None,
        direction: str = "backward",
        depth: int = 5,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"action": action}
        if action == "prove":
            if repo_path is not None:
                args["repo_path"] = repo_path
            if commit is not None:
                args["commit"] = commit
            if receipt_id is not None:
                args["receipt_id"] = receipt_id
            if out is not None:
                args["out"] = out
            if from_handle is not None and commit is None and receipt_id is None:
                if str(from_handle).startswith(("eff-", "rcpt-")):
                    args["receipt_id"] = from_handle
                else:
                    args["commit"] = from_handle
            return self.call_tool("causal_walk", args)
        if action == "walk":
            args["direction"] = direction
            args["depth"] = depth
        if from_handle is not None:
            args["from_handle"] = from_handle
        if targets is not None:
            args["targets"] = targets
        if repo_path is not None:
            args["repoPath"] = repo_path
        if commit is not None:
            args["commit"] = commit
        return self.call_tool("causal_walk", args)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)

    def __enter__(self) -> "VestigeClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class AsyncVestigeClient:
    """Async wrapper delegating cleanly to `VestigeClient` via `asyncio.to_thread`."""

    def __init__(self, **kwargs: Any) -> None:
        self._sync = VestigeClient(**kwargs)

    async def remember(self, content: str, **kwargs: Any) -> ProofReceipt:
        return await asyncio.to_thread(self._sync.remember, content, **kwargs)

    async def recall(self, handle: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync.recall, handle, **kwargs)

    async def causal_walk(self, from_handle: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync.causal_walk, from_handle, **kwargs)

    async def close(self) -> None:
        await asyncio.to_thread(self._sync.close)

    async def __aenter__(self) -> "AsyncVestigeClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
