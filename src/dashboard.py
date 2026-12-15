r"""Phase 9: Interactive Coach Analytics Dashboard Server (Zero External Dependencies).

Serves dark-theme coach analytics UI, enriched telemetry APIs, and byte-range video streaming
so HTML5 video scrubbing and the 2D tactical pitch canvas remain frame-synchronized.

Usage:
  .\venv\Scripts\python.exe src\dashboard.py --telemetry outputs\messi_telemetry.json
"""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

from tactical_engine import build_coach_match_report_md


OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
TEMPLATE_PATH = Path(__file__).resolve().with_name("dashboard_template.html")


def _discover_matches(outputs_dir: Path) -> list[dict]:
    matches = []
    if not outputs_dir.exists():
        return matches
    for tp in sorted(outputs_dir.glob("*_telemetry.json")):
        stem = tp.name.replace("_telemetry.json", "")
        vid_path = outputs_dir / f"{stem}_analytics.mp4"
        matches.append(
            {
                "id": stem,
                "telemetry_file": str(tp),
                "has_video": vid_path.exists(),
                "video_url": f"/video/{stem}_analytics.mp4" if vid_path.exists() else None,
            }
        )
    return matches


class DashboardHandler(BaseHTTPRequestHandler):
    default_stem: str = "messi"

    def log_message(self, format, *args):
        return  # Keep terminal clean

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_range_file(self, file_path: Path):
        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Video not found")
            return
        file_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        ctype = ctype or "application/octet-stream"
        range_hdr = self.headers.get("Range")

        start, end = 0, file_size - 1
        status = HTTPStatus.OK
        if range_hdr and range_hdr.startswith("bytes="):
            parts = range_hdr.replace("bytes=", "").split("-")
            try:
                if parts[0]:
                    start = int(parts[0])
                if len(parts) > 1 and parts[1]:
                    end = min(file_size - 1, int(parts[1]))
                status = HTTPStatus.PARTIAL_CONTENT
            except ValueError:
                start, end = 0, file_size - 1

        if start > end or start >= file_size:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        with open(file_path, "rb") as fp:
            fp.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fp.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except BrokenPipeError:
                    break
                remaining -= len(chunk)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not TEMPLATE_PATH.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "dashboard_template.html missing")
                return
            html = TEMPLATE_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/matches":
            self._send_json({"default": self.default_stem, "matches": _discover_matches(OUTPUTS_DIR)})
            return

        if path == "/api/telemetry":
            qs = parse_qs(parsed.query)
            stem = qs.get("match", [self.default_stem])[0]
            stem = Path(stem).name
            tpath = OUTPUTS_DIR / f"{stem}_telemetry.json"
            if not tpath.exists():
                self._send_json({"error": f"Telemetry not found: {tpath}"}, status=404)
                return
            with open(tpath, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            data["_video_url"] = f"/video/{stem}_analytics.mp4" if (OUTPUTS_DIR / f"{stem}_analytics.mp4").exists() else None
            self._send_json(data)
            return

        if path == "/api/report":
            qs = parse_qs(parsed.query)
            stem = Path(qs.get("match", [self.default_stem])[0]).name
            tpath = OUTPUTS_DIR / f"{stem}_telemetry.json"
            if not tpath.exists():
                self._send_json({"error": f"Telemetry not found: {tpath}"}, status=404)
                return
            with open(tpath, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            md = build_coach_match_report_md(
                stem,
                data.get("metadata", {}),
                (data.get("summary") or {}).get("player_stats", []),
                (data.get("summary") or {}).get("tactical") or {},
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{stem}_coach_report.md"')
            self.send_header("Content-Length", str(len(md)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(md)
            return

        if path.startswith("/video/"):
            fname = Path(path.replace("/video/", "", 1)).name
            self._serve_range_file(OUTPUTS_DIR / fname)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def create_server(telemetry_path: Path | None = None, host: str = "127.0.0.1", port: int = 8501):
    stem = "messi"
    if telemetry_path is not None:
        stem = telemetry_path.name.replace("_telemetry.json", "")
    DashboardHandler.default_stem = stem
    return ThreadingHTTPServer((host, port), DashboardHandler)


def launch_dashboard(telemetry_path: Path | None = None, host: str = "127.0.0.1", port: int = 8501, open_browser: bool = True):
    server = create_server(telemetry_path=telemetry_path, host=host, port=port)
    url = f"http://{host}:{port}/"
    print(f"\nCoach Analytics Dashboard running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Coach Dashboard.")
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="Launch Football Coach Analytics Dashboard")
    parser.add_argument("--telemetry", type=str, default="outputs/messi_telemetry.json", help="Default telemetry JSON path")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    launch_dashboard(
        telemetry_path=Path(args.telemetry),
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
