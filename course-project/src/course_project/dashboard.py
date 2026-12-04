"""Read-only local browser viewer for recorded controller training progress."""

from __future__ import annotations

import json
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _waiting_state(error: str | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": "waiting",
        "updated_at": None,
        "step": 0,
        "total_steps": None,
        "episode": 0,
        "phase": "random exploration",
        "episode_rmse_deg": None,
        "tracking": [],
        "episodes": [],
    }
    if error:
        state["error"] = error
    return state


def _read_state(progress_dir: Path) -> dict[str, Any]:
    """Read one atomic logger snapshot; never expose other directory contents."""
    try:
        snapshot = (progress_dir / "live.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return _waiting_state()
    except (OSError, UnicodeError):
        return _waiting_state("The progress snapshot could not be read yet.")
    try:
        state = json.loads(
            snapshot,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("unsupported progress snapshot")
        # JSON numeric exponents can overflow to infinity even without a NaN token.
        json.dumps(state, allow_nan=False)
        return state
    except (ValueError, TypeError):
        return _waiting_state("Waiting for a valid progress snapshot.")


class _DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, progress_dir: Path, page: bytes, **kwargs: Any) -> None:
        self.progress_dir = progress_dir
        self.page = page
        super().__init__(*args, **kwargs)

    def _respond(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._respond(200, self.page, "text/html; charset=utf-8")
        elif path == "/api/state":
            body = json.dumps(_read_state(self.progress_dir), allow_nan=False).encode("utf-8")
            self._respond(200, body, "application/json; charset=utf-8")
        elif path == "/favicon.ico":
            self._respond(204, b"", "image/x-icon")
        else:
            self._respond(404, b"Not found\n", "text/plain; charset=utf-8")

    def do_HEAD(self) -> None:
        self.do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        # One-second polling should not flood the training terminal.
        pass


def _create_server(progress_dir: Path, port: int) -> ThreadingHTTPServer:
    if not 0 <= port <= 65535:
        raise ValueError("dashboard port must be between 0 and 65535")
    page = files("course_project").joinpath("dashboard.html").read_bytes()
    handler = partial(
        _DashboardHandler,
        progress_dir=progress_dir.expanduser().resolve(),
        page=page,
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def serve_dashboard(progress_dir: Path, port: int = 8765, open_browser: bool = True) -> None:
    """Serve progress on loopback until Ctrl-C, without modifying training files.

    Starting before the progress folder exists is supported. After training
    finishes, the final snapshot remains visible until this viewer is stopped.
    """
    server = _create_server(Path(progress_dir), port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Live controller dashboard: {url}", flush=True)
    print("Leave this running while training; press Ctrl-C to close the viewer.", flush=True)
    try:
        if open_browser:
            webbrowser.open(url)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
