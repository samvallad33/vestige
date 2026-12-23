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
_INIT_PARAMS = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "vestige-client-py", "version": "7.2.1"},
}
_INIT_NOTIF = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})


class VestigeError(RuntimeError):
    """Raised when the Vestige kernel returns an error or reason code."""


@dataclass(frozen=True)
class ProofReceipt:
    """Proof-carrying response wrapper returned by Vestige MCP tools."""

    node_id: Optional[str] = None
    receipt_id: Optional[str] = None
    canonical_hash: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict)


def extract_recall_rows(res: dict[str, Any], *, exclude_tombstones: bool = True) -> list[dict[str, Any]]:
    rows = list(res.get("nodes") or res.get("results") or res.get("memories") or [])
    return [r for r in rows if "tombstone" not in (r.get("tags") or [])] if exclude_tombstones else rows


def extract_node_ids(res: dict[str, Any]) -> list[str]:
    return [
        str(nid)
        for n in (res.get("nodes") or res.get("results") or [])
        if (nid := (n.get("id") or n.get("nodeId")))
    ]


def _home_dir() -> Path:
    return Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or "~").expanduser()


def default_data_dir() -> Path:
    if env_dir := os.environ.get("VESTIGE_DATA_DIR", "").strip():
        return Path(env_dir).expanduser().resolve()
    home = _home_dir()
    if sys.platform == "win32":
        primary = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming")) / "vestige" / "core" / "data"
    elif sys.platform == "darwin":
        primary = home / "Library" / "Application Support" / "com.vestige.core"
    else:
        primary = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share")) / "vestige"
    legacy = home / ".vestige" / "store"
    return legacy if not primary.exists() and legacy.exists() else primary


def default_reflex_socket(data_dir: Optional[Path] = None) -> Path:
    serve_sock = (data_dir or default_data_dir()) / ".serve.sock"
    return serve_sock if serve_sock.exists() else (_home_dir() / ".vestige" / "reflex.sock")


def _unwrap_mcp_result(res: dict[str, Any]) -> dict[str, Any]:
    if res.get("isError"):
        content = res.get("content", [])
        msg = content[0].get("text") if isinstance(content, list) and content and isinstance(content[0], dict) else "Vestige MCP tool returned error"
        raise VestigeError(str(msg))
    if isinstance(structured := res.get("structuredContent"), dict):
        return structured
    content = res.get("content", [])
    if isinstance(content, list) and content and "text" in content[0]:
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
        return {"name": tool, "arguments": arguments, "_meta": {"passportToken": token}} if token else {"name": tool, "arguments": arguments}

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
        except (OSError, ValueError) as exc:
            if tool == "remember":
                raise VestigeError(f"attach call failed during mutating remember call; refusing duplicate retry: {exc}") from exc
            return None

        try:
            if addr == "unix":
                sock_path = self.data_dir / ".serve.sock"
                if not hasattr(socket, "AF_UNIX") or not sock_path.exists():
                    return None
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect(str(sock_path))
            elif addr.startswith("pipe:"):
                return None
            else:
                port = int(addr)
                if not (0 < port <= 65535):
                    return None
                sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)

            with sock:
                reader = sock.makefile("r", encoding="utf-8", newline="\n")
                sock.sendall(f"vestige-attach/1 {token}\n".encode("utf-8"))
                if reader.readline().rstrip("\r\n") != f"vestige-attached/1 {owner_pid}":
                    return None
                init_id, call_id = self._next_id(), self._next_id()
                batch = "\n".join([
                    json.dumps({"jsonrpc": "2.0", "id": init_id, "method": "initialize", "params": _INIT_PARAMS}),
                    _INIT_NOTIF,
                    json.dumps({"jsonrpc": "2.0", "id": call_id, "method": "tools/call", "params": self._decorate_params(tool, arguments)}),
                ]) + "\n"
                sock.sendall(batch.encode("utf-8"))
                while line := reader.readline():
                    msg = json.loads(line)
                    if msg.get("id") == call_id:
                        if "error" in msg:
                            err = msg["error"]
                            raise VestigeError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                        return _unwrap_mcp_result(msg.get("result", {}))
                return None
        except VestigeError:
            raise
        except socket.timeout as exc:
            if tool == "remember":
                raise VestigeError("attach-timeout during mutating remember call; refusing duplicate retry") from exc
            return None
        except (OSError, ValueError) as exc:
            if tool == "remember":
                raise VestigeError(f"attach call failed during mutating remember call; refusing duplicate retry: {exc}") from exc
            return None

    def _ensure_stdio(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            env = {**os.environ, **({"VESTIGE_PASSPORT": self.passport_token} if self.passport_token else {})}
            self._proc = subprocess.Popen(
                [self.mcp_bin, "--data-dir", str(self.data_dir)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", env=env,
            )
            self._initialized = False
        if not self._initialized:
            self._rpc_stdio("initialize", _INIT_PARAMS)
            if self._proc.stdin is not None:
                self._proc.stdin.write(_INIT_NOTIF + "\n")
                self._proc.stdin.flush()
            self._initialized = True
        return self._proc

    def _rpc_stdio(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise VestigeError("vestige-mcp stdio transport is not open")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params}) + "\n")
        proc.stdin.flush()
        while line := proc.stdout.readline():
            msg = json.loads(line)
            if "id" in msg:
                if "error" in msg:
                    raise VestigeError(msg["error"].get("message", str(msg["error"])))
                return msg.get("result", {})
        raise VestigeError("vestige-mcp closed stdout unexpectedly")

    def call_tool(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool not in ALLOWED_AGENT_TOOLS:
            raise VestigeError(
                f"TOOL_NOT_EXPOSED_TO_AGENT: '{tool}' is disabled; Vestige exposes strictly 'recall', 'causal_walk', and 'remember'."
            )
        if self._transport is not None:
            return self._transport(tool, arguments)
        if (attached := self._try_attach_call(tool, arguments)) is not None:
            return attached
        if self._explicit_socket:
            if not hasattr(socket, "AF_UNIX"):
                raise VestigeError("Explicit Unix socket configured but AF_UNIX is unavailable on this platform")
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.connect(str(self.socket_path))
                    sock.sendall((json.dumps({"tool": tool, "arguments": arguments}) + "\n").encode("utf-8"))
                    if data := sock.recv(65536).decode("utf-8").strip():
                        return json.loads(data)
                    raise VestigeError(f"Empty response from explicit socket {self.socket_path}")
            except OSError as exc:
                raise VestigeError(f"Explicit socket {self.socket_path} failed: {exc}") from exc
        self._ensure_stdio()
        return _unwrap_mcp_result(self._rpc_stdio("tools/call", self._decorate_params(tool, arguments)))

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
        optional = {
            "tags": tags, "repo_path": repo_path, "files": files, "symbols": symbols,
            "links": links, "supersedes": supersedes, "closes": closes, "source": source,
            "source_url": source_url, "evidence": evidence, "implication": implication,
            "decision_why": decision_why, "root_cause": root_cause, "invariant": invariant,
            "rejected_alternatives": rejected_alternatives, "verification": verification,
        }
        args: dict[str, Any] = {"action": "save", "content": content, "node_type": node_type, "scope": scope}
        args.update({k: v for k, v in optional.items() if v})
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
            args["handle"] = f"file:{str(file).removeprefix('file:').replace(chr(92), '/').removeprefix('./')}"
            args["file"] = file
        for k, v in (("id", id), ("query", query), ("detail_level", detail_level)):
            if v is not None:
                args[k] = v
        if file is not None and "file" not in args:
            args["file"] = file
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
            for k, v in (("repo_path", repo_path), ("commit", commit), ("receipt_id", receipt_id), ("out", out)):
                if v is not None:
                    args[k] = v
            if from_handle is not None and commit is None and receipt_id is None:
                args["receipt_id" if str(from_handle).startswith(("eff-", "rcpt-")) else "commit"] = from_handle
            return self.call_tool("causal_walk", args)
        if action == "walk":
            args.update(direction=direction, depth=depth)
        for k, v in (("from_handle", from_handle), ("targets", targets), ("repoPath", repo_path), ("commit", commit)):
            if v is not None:
                args[k] = v
        return self.call_tool("causal_walk", args)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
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
