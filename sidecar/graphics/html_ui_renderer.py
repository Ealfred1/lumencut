#!/usr/bin/env python3
"""
LumenCut v1.4.0 Deterministic Transparent HTML5/CSS3/SVG UI Motion Sequence Renderer
- Drives locally installed Google Chrome (or Brave) headless via stdlib-only Chrome DevTools Protocol (CDP)
- ZERO Playwright/Chromium download required!
- Enforces transparent background (`Emulation.setDefaultBackgroundColorOverride` alpha=0) so live frosted-glass
  blur & refraction execute inside LumenCut's Metal `layer_3d.wgsl` against real video frames!
- Content-hash cached under `~/.lumencut/cache/html_ui/<sha256>/frame_%04d.png`.
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
]


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("No local Chrome/Brave/Chromium binary found for HTML UI sequence rendering")


class MiniCDPWebSocket:
    """Minimal stdlib-only RFC 6455 WebSocket client for local Chrome DevTools Protocol."""

    def __init__(self, ws_url: str):
        # ws://127.0.0.1:PORT/devtools/page/ID
        assert ws_url.startswith("ws://"), f"Expected ws:// URL, got {ws_url}"
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=30.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed unexpectedly")
            buf += chunk
        self._buf = buf.split(b"\r\n\r\n", 1)[1]
        self._id = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP WebSocket EOF")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        L = len(payload)
        if L < 126:
            header.append(0x80 | L)
        elif L < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", L))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", L))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_frame(self) -> str:
        while True:
            b0, b1 = self._recv_exact(2)
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            data = self._recv_exact(length)
            if opcode == 0x8:
                raise RuntimeError("CDP closed connection")
            if opcode == 0x9:
                continue  # ping
            if opcode in (0x1, 0x0):
                return data.decode("utf-8", errors="replace")

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._id += 1
        cid = self._id
        self.send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.recv_frame())
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def resolve_template_html(template_or_path: str) -> str:
    p = Path(template_or_path)
    if p.exists() and p.is_file():
        return p.read_text(encoding="utf-8")
    tpl_dir = Path(__file__).parent / "templates"
    cand = tpl_dir / f"{template_or_path}.html"
    if cand.exists():
        return cand.read_text(encoding="utf-8")
    if "<html" in template_or_path.lower() or "<div" in template_or_path.lower() or "<svg" in template_or_path.lower():
        return template_or_path
    raise FileNotFoundError(f"Unknown HTML template or path: {template_or_path}")


def render_html_ui_sequence(
    html_template_or_path: str,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    params: Dict[str, Any],
    cache_root: Optional[Path] = None,
) -> Dict[str, Any]:
    html_src = resolve_template_html(html_template_or_path)
    total_frames = max(1, int(round(duration_s * fps)))
    cache_dir_base = cache_root or (Path.home() / ".lumencut" / "cache" / "html_ui")
    cache_dir_base.mkdir(parents=True, exist_ok=True)

    sig = hashlib.sha256(
        json.dumps(
            {
                "html": html_src,
                "w": width,
                "h": height,
                "fps": round(fps, 3),
                "frames": total_frames,
                "params": params,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    out_dir = cache_dir_base / f"seq_{sig}"
    expected_last = out_dir / f"frame_{total_frames - 1:04d}.png"
    if expected_last.exists():
        return {
            "status": "cached",
            "sequence_dir": str(out_dir),
            "frame_count": total_frames,
            "width": width,
            "height": height,
            "fps": fps,
            "content_hash": sig,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    chrome_bin = find_chrome()
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="lumencut_cdp_") as tmp_dir:
        html_file = Path(tmp_dir) / "index.html"
        html_file.write_text(html_src, encoding="utf-8")
        user_data = Path(tmp_dir) / "profile"

        # Find a free local TCP port
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        proc = subprocess.Popen(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu-sandbox",
                "--hide-scrollbars",
                "--mute-audio",
                "--no-first-run",
                "--no-default-browser-check",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={user_data}",
                f"--window-size={width},{height}",
                f"file://{html_file}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws: Optional[MiniCDPWebSocket] = None
        try:
            ws_url = None
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.0) as resp:
                        pages = json.loads(resp.read().decode("utf-8"))
                        for pg in pages:
                            if pg.get("type") == "page" and pg.get("webSocketDebuggerUrl"):
                                ws_url = pg["webSocketDebuggerUrl"]
                                break
                    if ws_url:
                        break
                except Exception:
                    time.sleep(0.12)
            if not ws_url:
                raise RuntimeError("Timed out waiting for Chrome CDP target")

            ws = MiniCDPWebSocket(ws_url)
            ws.call("Page.enable")
            ws.call("Runtime.enable")
            ws.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            # Transparent alpha=0 background so live frosted-glass executes in Metal `layer_3d.wgsl`!
            ws.call("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": 0, "g": 0, "b": 0, "a": 0}})
            ws.call("Page.navigate", {"url": f"file://{html_file}"})
            time.sleep(0.25)

            params_js = json.dumps(params)
            for idx in range(total_frames):
                t_s = idx / max(fps, 1.0)
                prog = idx / max(total_frames - 1, 1)
                ws.call(
                    "Runtime.evaluate",
                    {
                        "expression": (
                            f"if (window.__lumencutSetTime) {{ "
                            f"window.__lumencutSetTime({t_s:.6f}, {prog:.6f}, {idx}, {params_js}); }}"
                        ),
                        "awaitPromise": False,
                    },
                )
                shot = ws.call(
                    "Page.captureScreenshot",
                    {"format": "png", "omitBackground": True, "fromSurface": True},
                )
                png_bytes = base64.b64decode(shot["data"])
                (out_dir / f"frame_{idx:04d}.png").write_bytes(png_bytes)
        finally:
            if ws:
                ws.close()
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()

    return {
        "status": "rendered",
        "sequence_dir": str(out_dir),
        "frame_count": total_frames,
        "width": width,
        "height": height,
        "fps": fps,
        "elapsed_s": round(time.time() - t0, 3),
        "content_hash": sig,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--params", default="{}")
    args = ap.parse_args()
    res = render_html_ui_sequence(
        args.template,
        args.width,
        args.height,
        args.fps,
        args.duration,
        json.loads(args.params),
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
