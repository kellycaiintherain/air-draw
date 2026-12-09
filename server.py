#!/usr/bin/env python3
"""Minimal local static server for AirDraw with guaranteed MIME types for .mjs/.wasm/.task."""
import http.server
import os
import socket
import threading
import time
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))


class AirDrawHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "application/javascript; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".wasm": "application/wasm",
        ".task": "application/octet-stream",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        # Avoid stale cache during local edits while keeping fast local loads
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format, *args):
        # Keep terminal output tidy
        pass


def pick_port(start_port=8765):
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def main():
    port = pick_port(8765)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), AirDrawHandler)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"

    print("==========================================")
    print("  AirDraw 隔空画板已启动！")
    print(f"  访问地址: {url}")
    print("  按 Ctrl+C 或关闭本窗口即可停止服务")
    print("==========================================")

    def open_browser():
        time.sleep(0.35)
        webbrowser.open(url)

    threading.Thread(target=open_browser, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 AirDraw 本地服务。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
