from __future__ import annotations

import json
from contextlib import contextmanager
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from course_project import dashboard


@contextmanager
def running_server(progress_dir):
    try:
        server = dashboard._create_server(progress_dir, 0)
    except PermissionError:
        pytest.skip("loopback sockets are unavailable in this sandbox")
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_missing_folder_waits_without_creating_files(tmp_path) -> None:
    folder = tmp_path / "not-started"
    state = dashboard._read_state(folder)
    assert state["status"] == "waiting"
    assert state["tracking"] == []
    assert state["episode_rmse_deg"] is None
    assert not folder.exists()


@pytest.mark.parametrize(
    "snapshot",
    [
        "{",
        "[]",
        '{"schema_version":2}',
        '{"schema_version":1,"x":NaN}',
        '{"schema_version":1,"x":1e999}',
    ],
)
def test_invalid_snapshot_is_reported_as_waiting(tmp_path, snapshot) -> None:
    (tmp_path / "live.json").write_text(snapshot)
    state = dashboard._read_state(tmp_path)
    assert state["status"] == "waiting"
    assert "valid progress snapshot" in state["error"]


def test_server_is_loopback_only_and_has_exact_read_only_routes(tmp_path) -> None:
    (tmp_path / "secret.txt").write_text("not dashboard data")
    with running_server(tmp_path) as (server, url):
        assert server.server_address[0] == "127.0.0.1"
        with urlopen(url + "/") as response:
            page = response.read().decode()
            assert "Controller training" in page
            assert "not held-out evaluation" in page
            assert 'fetch("/api/state"' in page
            assert "https://" not in page
            assert "Math.min(..." not in page
            assert response.headers["Cache-Control"] == "no-store, max-age=0"
            assert response.headers["X-Content-Type-Options"] == "nosniff"
        with urlopen(url + "/api/state?nocache=1") as response:
            assert json.load(response)["status"] == "waiting"
            assert response.headers["Content-Type"].startswith("application/json")
        for path in ("/secret.txt", "/../secret.txt", "/%2e%2e/secret.txt", "/api", "/live.json"):
            with pytest.raises(HTTPError) as exc:
                urlopen(url + path)
            assert exc.value.code == 404


def test_server_reads_latest_snapshot_and_keeps_finished_state(tmp_path) -> None:
    state = {
        "schema_version": 1,
        "status": "training",
        "updated_at": 123456789.0,
        "step": 50,
        "total_steps": 100,
        "episode": 1,
        "phase": "random exploration",
        "episode_rmse_deg": 1.25,
        "tracking": [{"time_s": 0.5, "target_deg": 4.0, "actual_deg": 2.75}],
        "episodes": [],
    }
    with running_server(tmp_path) as (_, url):
        (tmp_path / "live.json").write_text(json.dumps(state))
        with urlopen(url + "/api/state") as response:
            assert json.load(response) == state
        state["status"] = "finished"
        state["step"] = 100
        state["episodes"] = [{"step": 100, "return": -10.0, "length": 100, "partial": False}]
        (tmp_path / "live.json").write_text(json.dumps(state))
        for _ in range(2):
            with urlopen(url + "/api/state") as response:
                assert json.load(response) == state


def test_serve_closes_after_keyboard_interrupt_and_opens_browser(tmp_path, monkeypatch, capsys):
    class Server:
        server_port = 12345
        closed = False

        def serve_forever(self, poll_interval):
            assert poll_interval == 0.25
            raise KeyboardInterrupt

        def server_close(self):
            self.closed = True

    server = Server()
    opened = []
    monkeypatch.setattr(dashboard, "_create_server", lambda path, port: server)
    monkeypatch.setattr(dashboard.webbrowser, "open", opened.append)
    dashboard.serve_dashboard(tmp_path)
    assert opened == ["http://127.0.0.1:12345/"]
    assert server.closed
    assert "12345" in capsys.readouterr().out


def test_serve_no_browser_option_and_unexpected_error_still_closes(tmp_path, monkeypatch):
    class Server:
        server_port = 12345
        closed = False

        def serve_forever(self, poll_interval):
            raise RuntimeError("test error")

        def server_close(self):
            self.closed = True

    server = Server()
    monkeypatch.setattr(dashboard, "_create_server", lambda path, port: server)
    monkeypatch.setattr(dashboard.webbrowser, "open", lambda url: pytest.fail("browser opened"))
    with pytest.raises(RuntimeError, match="test error"):
        dashboard.serve_dashboard(tmp_path, open_browser=False)
    assert server.closed


@pytest.mark.parametrize("port", [-1, 65536])
def test_invalid_port_is_rejected(tmp_path, port):
    with pytest.raises(ValueError, match="port"):
        dashboard._create_server(tmp_path, port)
