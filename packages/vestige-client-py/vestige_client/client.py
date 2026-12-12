"""Zero-config sync & async IPC / MCP stdio client for Vestige."""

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
    """Zero-config synchronous client for Vestige.

    Attaches directly to a live `<data_dir>/.serve.endpoint` (`vestige-attach/1`
    handshake over `.serve.sock` or loopback TCP) or spawns `vestige-mcp` over
    stdio MCP JSON-RPC on demand. Zero cloud accounts, zero API keys.
    """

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

    def session(self, action: str = "start", **kwargs: Any) -> dict[str, Any]:
        return self.call_tool("session", {"action": action, **kwargs})

    def remember(
        self,
        content: str,
        *,
        node_type: str = "note",
        tags: Optional[list[str]] = None,
        files: Optional[list[str]] = None,
        links: Optional[list[str]] = None,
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
        if files:
            args["files"] = files
        if links:
            args["links"] = links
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
        query: Optional[str] = None,
        limit: int = 10,
        scope: str = "user",
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"limit": limit, "scope": scope}
        if handle is not None:
            args["handle"] = handle
        if query is not None:
            args["query"] = query
        return self.call_tool("recall", args)

    def causal_walk(
        self, from_handle: str, *, direction: str = "backward", depth: int = 5
    ) -> dict[str, Any]:
        return self.call_tool(
            "causal_walk",
            {"from_handle": from_handle, "direction": direction, "depth": depth},
        )

    def curate(self, action: str, handle: str, **kwargs: Any) -> dict[str, Any]:
        return self.call_tool("curate", {"action": action, "handle": handle, **kwargs})

    def precedent(self, action: str = "list", **kwargs: Any) -> dict[str, Any]:
        return self.call_tool("precedent", {"action": action, **kwargs})

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(timeout=2)
            self._proc = None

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

    async def causal_walk(self, from_handle: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._sync.causal_walk, from_handle, **kwargs)

    async def close(self) -> None:
        await asyncio.to_thread(self._sync.close)
