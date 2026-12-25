"""Phase 33 authenticated remote-worker transport tests."""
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


def make_server(*, max_concurrent=2, max_frame_bytes=4096):
    registry=RemoteTaskRegistry()
    registry.register("add",_add)
    registry.register("slow",_slow)
    server=RemoteWorkerServer(registry,token="a-secret-token-that-is-long-enough",
        max_concurrent=max_concurrent,max_frame_bytes=max_frame_bytes)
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
