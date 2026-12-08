#!/usr/bin/env python3
"""RegAllocStudio v0.1 Local Web Studio Server (zero external dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import engine

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 10 * 1024 * 1024


def _resolve_problem(payload: dict[str, Any]) -> engine.RegAllocProblem:
    if payload.get("preset"):
        reg_count = payload.get("reg_count")
        spill_scale = float(payload.get("spill_scale", 1.0))
        coalesce_scale = float(payload.get("coalesce_scale", 1.0))
        return engine.build_preset(
            str(payload["preset"]),
            reg_count=int(reg_count) if reg_count is not None else None,
            spill_scale=spill_scale,
            coalesce_scale=coalesce_scale,
        )

    fmt = str(payload.get("format", "")).lower().strip()
    content = payload.get("content")
    filename = str(payload.get("filename", "uploaded"))
    if content is None:
        raise ValueError("Request must include either 'preset' or ('format' + 'content')")
    if fmt == "pbqp":
        return engine.parse_pbqp_text(str(content), name=filename)
    if fmt == "json":
        return engine.parse_json_ir(str(content), name=filename)
    raise ValueError(f"Unsupported format '{fmt}'. Expected 'pbqp' or 'json'.")


class RegAllocHandler(BaseHTTPRequestHandler):
    server_version = "RegAllocStudio/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj: Any) -> None:
        self._send_bytes(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI index.html not found"})
                return
            self._send_bytes(HTTPStatus.OK, index_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "version": "0.1.0",
                "solver_ready": engine.SOLVER_BIN.exists(),
                "presets_count": len(engine.PRESET_BUILDERS),
            })
            return

        if path == "/api/presets":
            self._send_json(HTTPStatus.OK, {"presets": engine.list_presets()})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid request body: {exc}"})
            return

        if path == "/api/solve":
            try:
                prob = _resolve_problem(payload)
                time_ms = int(payload.get("time_ms", 250))
                res = engine.solve_problem(prob, time_ms=time_ms)
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/export":
            try:
                prob = _resolve_problem(payload)
                time_ms = int(payload.get("time_ms", 250))
                kind = str(payload.get("export_format", "c_header")).lower().strip()
                res = engine.solve_problem(prob, time_ms=time_ms)
                if kind == "c_header":
                    text = engine.export_c_header(prob, res)
                    self._send_bytes(
                        HTTPStatus.OK,
                        text.encode("utf-8"),
                        "text/plain; charset=utf-8",
                        {"Content-Disposition": 'attachment; filename="regalloc_plan.h"'},
                    )
                elif kind == "pbqp":
                    text = engine.serialize_pbqp(prob)
                    self._send_bytes(
                        HTTPStatus.OK,
                        text.encode("utf-8"),
                        "text/plain; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="{prob.id}.pbqp"'},
                    )
                elif kind == "svg":
                    text = engine.export_svg_swimlane(prob, res)
                    self._send_bytes(
                        HTTPStatus.OK,
                        text.encode("utf-8"),
                        "image/svg+xml; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="{prob.id}_swimlanes.svg"'},
                    )
                else:
                    raise ValueError(f"Unsupported export_format '{kind}'. Expected 'c_header', 'pbqp', or 'svg'.")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})


def main() -> int:
    parser = argparse.ArgumentParser(description="RegAllocStudio v0.1 Local Web Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default: 8766)")
    parser.add_argument("--quiet", action="store_true", help="Suppress access logs")
    args = parser.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), RegAllocHandler)
    srv.quiet = args.quiet  # type: ignore[attr-defined]
    print(f"RegAllocStudio v0.1 listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
