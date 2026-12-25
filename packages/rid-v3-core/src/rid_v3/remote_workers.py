"""Authenticated, bounded JSON RPC for explicitly registered RID worker tasks.

The transport never unpickles remote payloads and never accepts arbitrary
callables from a client. Use TLS or a trusted network: HMAC authenticates
requests but does not encrypt traffic.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import socket
import socketserver
import secrets
import time
from collections import OrderedDict
import ssl
import struct
import threading
from collections.abc import Callable
from typing import Any


class RemoteExecutionError(RuntimeError):
    """Remote worker rejected a request or reported a task failure."""


def _token_bytes(token: str | bytes) -> bytes:
    value = token.encode("utf-8") if isinstance(token, str) else token
    if not isinstance(value, bytes) or len(value) < 16:
        raise ValueError("remote worker token must contain at least 16 bytes")
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _read_exact(stream, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        part = stream.read(count - len(chunks))
        if not part:
            raise ConnectionError("remote worker closed an incomplete frame")
        chunks.extend(part)
    return bytes(chunks)


def _write_frame(stream, value: dict, max_frame_bytes: int, token: bytes) -> None:
    envelope = {"payload": value,
                "signature": hmac.new(token, _canonical(value), hashlib.sha256).hexdigest()}
    data = _canonical(envelope)
    if len(data) > max_frame_bytes:
        value = {"ok": False, "id": value.get("id"),
                 "error": {"type": "ResponseTooLarge", "message": "response exceeds frame limit"}}
        envelope = {"payload": value,
                    "signature": hmac.new(token, _canonical(value), hashlib.sha256).hexdigest()}
        data = _canonical(envelope)
    stream.write(struct.pack("!I", len(data)) + data)
    stream.flush()


class RemoteTaskRegistry:
    """Thread-safe allowlist of task names mapped to trusted local callables."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, Callable] = {}

    def register(self, name: str, function: Callable, *, replace: bool = False) -> None:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("task name must be a non-empty string of at most 128 characters")
        if not callable(function):
            raise TypeError("registered task must be callable")
        if type(replace) is not bool:
            raise TypeError("replace must be a boolean")
        with self._lock:
            if name in self._tasks and not replace:
                raise ValueError(f"task is already registered: {name}")
            self._tasks[name] = function

    def resolve(self, name: str) -> Callable:
        with self._lock:
            try:
                return self._tasks[name]
            except KeyError as exc:
                raise RemoteExecutionError(f"unknown registered task: {name}") from exc


class _RemoteServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = True

    def __init__(self, address, handler, *, token: bytes, registry: RemoteTaskRegistry,
                 max_frame_bytes: int, max_concurrent: int, request_timeout_s: float,
                 ssl_context: ssl.SSLContext | None):
        self.token = token
        self.registry = registry
        self.max_frame_bytes = max_frame_bytes
        self.request_timeout_s = float(request_timeout_s)
        self.slots = threading.BoundedSemaphore(max_concurrent)
        self.ssl_context = ssl_context
        self.nonce_lock = threading.Lock()
        self.nonces: OrderedDict[str, float] = OrderedDict()
        self.nonce_ttl_seconds = 60.0
        self.max_cached_nonces = 100_000
        super().__init__(address, handler)

    def claim_nonce(self, nonce: str, issued_at: float) -> None:
        now = time.time()
        if abs(now - issued_at) > self.nonce_ttl_seconds:
            raise PermissionError("request timestamp is outside the replay window")
        with self.nonce_lock:
            while self.nonces:
                oldest, timestamp = next(iter(self.nonces.items()))
                if now - timestamp <= self.nonce_ttl_seconds:
                    break
                self.nonces.pop(oldest)
            if nonce in self.nonces:
                raise PermissionError("request replay detected")
            if len(self.nonces) >= self.max_cached_nonces:
                raise RemoteExecutionError("worker replay cache is full")
            self.nonces[nonce] = now

    def get_request(self):
        request, address = super().get_request()
        # Bound both the TLS handshake and request-frame reads. Without a socket
        # deadline, unauthenticated slow clients can occupy every worker slot.
        request.settimeout(self.request_timeout_s)
        if self.ssl_context is not None:
            try:
                request = self.ssl_context.wrap_socket(request, server_side=True)
                request.settimeout(self.request_timeout_s)
            except BaseException:
                request.close()
                raise
        return request, address

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                with request.makefile("wb") as stream:
                    _write_frame(stream, {
                        "id": None, "ok": False,
                        "error": {"type": "WorkerBusy", "message": "worker concurrency limit reached"},
                    }, self.max_frame_bytes, self.token)
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class _RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        task_id = None
        try:
            size = struct.unpack("!I", _read_exact(self.rfile, 4))[0]
            if size <= 0 or size > self.server.max_frame_bytes:
                raise ValueError("request frame size is invalid")
            envelope = json.loads(_read_exact(self.rfile, size).decode("utf-8"),
                                  parse_constant=lambda value: (_ for _ in ()).throw(
                                      ValueError(f"invalid JSON number: {value}")))
            if not isinstance(envelope, dict) or set(envelope) != {"payload", "signature"}:
                raise ValueError("invalid request envelope")
            payload, signature = envelope["payload"], envelope["signature"]
            if not isinstance(payload, dict) or not isinstance(signature, str):
                raise ValueError("invalid request payload or signature")
            expected = hmac.new(self.server.token, _canonical(payload), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, signature):
                raise PermissionError("request authentication failed")
            task_id = payload.get("task_id")
            name, args, kwargs = payload.get("task"), payload.get("args"), payload.get("kwargs")
            nonce, issued_at = payload.get("nonce"), payload.get("issued_at")
            if (set(payload) != {"task_id", "task", "args", "kwargs", "nonce", "issued_at"}
                    or not isinstance(task_id, str) or not task_id or len(task_id) > 256
                    or not isinstance(name, str) or not isinstance(args, list)
                    or not isinstance(kwargs, dict) or not isinstance(nonce, str)
                    or len(nonce) != 32 or any(ch not in "0123456789abcdef" for ch in nonce)
                    or type(issued_at) not in (int, float) or not math.isfinite(issued_at)):
                raise ValueError("invalid task request fields")
            self.server.claim_nonce(nonce, float(issued_at))
            function = self.server.registry.resolve(name)
            result = function(*args, **kwargs)
            response = {"id": task_id, "ok": True, "result": result}
            _canonical(response)  # Reject non-JSON and non-finite task results.
        except BaseException as exc:
            response = {
                "id": task_id, "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)[:512]},
            }
        _write_frame(self.wfile, response, self.server.max_frame_bytes, self.server.token)


class RemoteWorkerServer:
    """Lifecycle wrapper for a bounded authenticated JSON-RPC worker endpoint."""

    def __init__(self, registry: RemoteTaskRegistry, *, token: str | bytes,
                 host: str = "127.0.0.1", port: int = 0,
                 max_frame_bytes: int = 1024 * 1024, max_concurrent: int = 4,
                 request_timeout_s: float = 10.0,
                 ssl_context: ssl.SSLContext | None = None) -> None:
        if not isinstance(registry, RemoteTaskRegistry):
            raise TypeError("registry must be a RemoteTaskRegistry")
        if type(max_frame_bytes) is not int or max_frame_bytes < 1024:
            raise ValueError("max_frame_bytes must be an integer >= 1024")
        if type(max_concurrent) is not int or max_concurrent <= 0:
            raise ValueError("max_concurrent must be a positive integer")
        if (type(request_timeout_s) not in (int, float)
                or not math.isfinite(request_timeout_s) or request_timeout_s <= 0):
            raise ValueError("request_timeout_s must be positive and finite")
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise TypeError("ssl_context must be an SSLContext or None")
        self._server = _RemoteServer(
            (host, port), _RequestHandler, token=_token_bytes(token),
            registry=registry, max_frame_bytes=max_frame_bytes,
            max_concurrent=max_concurrent, request_timeout_s=request_timeout_s,
            ssl_context=ssl_context,
        )
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def start(self) -> "RemoteWorkerServer":
        if self._closed:
            raise RuntimeError("remote worker server is closed")
        if self._thread is not None:
            raise RuntimeError("remote worker server has already been started")
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="rid-v3-remote-worker", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread is None:
            self._server.server_close()
            return
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)
        self._thread = None

    def __enter__(self) -> "RemoteWorkerServer":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class RemoteWorkerClient:
    """Synchronous JSON-RPC client with bounded frames, timeouts, and optional TLS."""

    def __init__(self, host: str, port: int, *, token: str | bytes,
                 timeout: float = 5.0, max_frame_bytes: int = 1024 * 1024,
                 ssl_context: ssl.SSLContext | None = None) -> None:
        if not isinstance(host, str) or not host:
            raise ValueError("host must be a non-empty string")
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError("port must be in [1, 65535]")
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or timeout <= 0):
            raise ValueError("timeout must be positive and finite")
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise TypeError("ssl_context must be an SSLContext or None")
        if type(max_frame_bytes) is not int or max_frame_bytes < 1024:
            raise ValueError("max_frame_bytes must be an integer >= 1024")
        self.host, self.port = host, port
        self.token = _token_bytes(token)
        self.timeout, self.max_frame_bytes = float(timeout), max_frame_bytes
        self.ssl_context = ssl_context

    def call(self, task_id: str, task: str, *args: Any, **kwargs: Any):
        if not isinstance(task_id, str) or not task_id or len(task_id) > 256:
            raise ValueError("task_id must be a non-empty string of at most 256 characters")
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a registered task name")
        payload = {"task_id": task_id, "task": task, "args": list(args), "kwargs": kwargs,
                   "nonce": secrets.token_hex(16), "issued_at": time.time()}
        signature = hmac.new(self.token, _canonical(payload), hashlib.sha256).hexdigest()
        request = _canonical({"payload": payload, "signature": signature})
        if len(request) > self.max_frame_bytes:
            raise ValueError("request exceeds client frame limit")
        raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            connection = (self.ssl_context.wrap_socket(raw, server_hostname=self.host)
                          if self.ssl_context is not None else raw)
            with connection:
                connection.settimeout(self.timeout)
                connection.sendall(struct.pack("!I", len(request)) + request)
                reader = connection.makefile("rb")
                size = struct.unpack("!I", _read_exact(reader, 4))[0]
                if size <= 0 or size > self.max_frame_bytes:
                    raise RemoteExecutionError("remote response frame size is invalid")
                envelope = json.loads(_read_exact(reader, size).decode("utf-8"))
                reader.close()
                if not isinstance(envelope, dict) or set(envelope) != {"payload", "signature"}:
                    raise RemoteExecutionError("invalid remote response envelope")
                response_payload, response_signature = envelope["payload"], envelope["signature"]
                expected_signature = hmac.new(
                    self.token, _canonical(response_payload), hashlib.sha256
                ).hexdigest()
                if not isinstance(response_signature, str) or not hmac.compare_digest(
                    expected_signature, response_signature
                ):
                    raise RemoteExecutionError("remote response authentication failed")
                response = response_payload
        finally:
            if raw.fileno() != -1:
                raw.close()
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            raise RemoteExecutionError("invalid remote response")
        if not response["ok"]:
            error = response.get("error", {})
            raise RemoteExecutionError(
                f"{error.get('type', 'RemoteError')}: {error.get('message', 'request failed')}"
            )
        if response.get("id") != task_id:
            raise RemoteExecutionError("remote response task ID mismatch")
        return response.get("result")


__all__ = ("RemoteExecutionError", "RemoteTaskRegistry", "RemoteWorkerServer", "RemoteWorkerClient")
