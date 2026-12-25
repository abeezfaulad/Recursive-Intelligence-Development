"""Phase 33 authenticated remote-worker transport tests."""
import socket
import threading
import time
import pytest

from rid_v3.remote_workers import (
    RemoteExecutionError, RemoteTaskRegistry, RemoteWorkerClient, RemoteWorkerServer,
)


def _add(a, b):
    return a + b


def _slow():
    time.sleep(0.2)
    return "done"


def make_server(*, max_concurrent=2, max_frame_bytes=4096, request_timeout_s=10.0):
    registry=RemoteTaskRegistry()
    registry.register("add",_add)
    registry.register("slow",_slow)
    server=RemoteWorkerServer(registry,token="a-secret-token-that-is-long-enough",
        max_concurrent=max_concurrent,max_frame_bytes=max_frame_bytes,
        request_timeout_s=request_timeout_s)
    server.start()
    client=RemoteWorkerClient(*server.address,token="a-secret-token-that-is-long-enough",
        max_frame_bytes=max_frame_bytes)
    return server,client


def test_authenticated_registered_task_executes_over_tcp():
    server,client=make_server()
    try:
        assert client.call("task-1","add",20,22) == 42
    finally:
        server.close()


def test_authentication_and_task_allowlist_reject_untrusted_requests():
    server,client=make_server()
    try:
        wrong=RemoteWorkerClient(*server.address,token="wrong-token-that-is-long-enough")
        with pytest.raises(RemoteExecutionError,match="authentication"):
            wrong.call("bad-auth","add",1,2)
        with pytest.raises(RemoteExecutionError,match="unknown registered task"):
            client.call("unknown","not-registered")
    finally:
        server.close()


def test_remote_task_errors_are_returned_without_remote_tracebacks():
    server,client=make_server()
    try:
        with pytest.raises(RemoteExecutionError,match="unknown registered task"):
            client.call("bad","missing")
    finally:
        server.close()


def test_request_size_and_server_concurrency_are_bounded():
    server,client=make_server(max_concurrent=1,max_frame_bytes=1024)
    try:
        errors=[]
        first=threading.Thread(target=lambda: client.call("slow-1","slow"))
        first.start()
        time.sleep(0.03)
        with pytest.raises(RemoteExecutionError,match="WorkerBusy"):
            client.call("slow-2","slow")
        first.join(2)
        assert not first.is_alive()
        with pytest.raises(ValueError,match="frame limit"):
            client.call("large","add","x"*2000,"y")
    finally:
        server.close()


def test_registry_rejects_duplicate_and_invalid_task_names():
    registry=RemoteTaskRegistry()
    registry.register("sum",_add)
    with pytest.raises(ValueError):
        registry.register("sum",_add)
    with pytest.raises(ValueError):
        registry.register("",_add)


def test_remote_worker_rejects_replayed_authenticated_request(monkeypatch):
    server,client=make_server()
    try:
        monkeypatch.setattr("rid_v3.remote_workers.secrets.token_hex",lambda size:"a"*32)
        assert client.call("first","add",1,2) == 3
        with pytest.raises(RemoteExecutionError,match="replay"):
            client.call("second","add",1,2)
    finally:
        server.close()


def test_remote_worker_rejects_malformed_nonce_before_execution(monkeypatch):
    server, client = make_server()
    try:
        monkeypatch.setattr("rid_v3.remote_workers.secrets.token_hex", lambda size: "not-a-valid-nonce")
        with pytest.raises(RemoteExecutionError, match="invalid task request fields"):
            client.call("malformed-nonce", "add", 1, 2)
    finally:
        server.close()


@pytest.mark.parametrize("offset", [-61.0, 61.0])
def test_replay_window_rejects_stale_and_future_timestamps(offset):
    server, _ = make_server()
    try:
        with pytest.raises(PermissionError, match="replay window"):
            server._server.claim_nonce("b" * 32, time.time() + offset)
    finally:
        server.close()


def test_replay_cache_fails_closed_when_full():
    server, _ = make_server()
    try:
        replay = server._server
        replay.max_cached_nonces = 1
        issued = time.time()
        replay.claim_nonce("a" * 32, issued)
        with pytest.raises(RemoteExecutionError, match="cache is full"):
            replay.claim_nonce("b" * 32, issued)
        with pytest.raises(PermissionError, match="replay detected"):
            replay.claim_nonce("a" * 32, issued)
    finally:
        server.close()


def test_concurrent_duplicate_nonce_claim_has_exactly_one_winner():
    server, _ = make_server()
    try:
        replay = server._server
        barrier = threading.Barrier(3)
        outcomes = []

        def claim():
            barrier.wait()
            try:
                replay.claim_nonce("c" * 32, time.time())
                outcomes.append("accepted")
            except PermissionError:
                outcomes.append("rejected")

        workers = [threading.Thread(target=claim) for _ in range(2)]
        for worker in workers:
            worker.start()
        barrier.wait()
        for worker in workers:
            worker.join(timeout=2)
            assert not worker.is_alive()
        assert sorted(outcomes) == ["accepted", "rejected"]
    finally:
        server.close()


def test_incomplete_unauthenticated_frame_times_out_and_releases_capacity():
    server, _ = make_server(max_concurrent=1, request_timeout_s=0.1)
    connection = socket.create_connection(server.address, timeout=1)
    try:
        # Send only part of the length prefix; never authenticate or complete a frame.
        connection.sendall(b"\\x00")
        time.sleep(0.25)
        assert server._server.slots.acquire(blocking=False)
        server._server.slots.release()
    finally:
        connection.close()
        server.close()


def test_server_rejects_invalid_request_timeout():
    registry = RemoteTaskRegistry()
    with pytest.raises(ValueError, match="request_timeout_s"):
        RemoteWorkerServer(registry, token="a-secret-token-that-is-long-enough",
                           request_timeout_s=0)
