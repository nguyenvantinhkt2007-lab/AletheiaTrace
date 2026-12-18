"""Single-user, loopback-only local browser UI. No remote endpoints or telemetry."""
from __future__ import annotations

import argparse
import json
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .core import MAX_BYTES, inspect_image

PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AletheiaTrace · Local lab</title>
<style>body{font:16px system-ui;max-width:760px;margin:32px auto;padding:0 16px;
color:#19222d;background:#f5f7fa}section{background:white;padding:20px;border-radius:12px}
button{padding:10px 16px;margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}
small{color:#4b5563}input{max-width:100%}</style>
<h1>AletheiaTrace</h1><p>Pháp chứng ảnh · xử lý cục bộ</p>
<section><p>Chọn PNG, JPEG hoặc WebP (tối đa 25 MiB). Không tải ảnh lên Internet.
Không có kết luận tự động về nguồn mô hình hay danh tính.</p>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp">
<p><label><input id="raw" type="checkbox"> Hiển thị metadata thô (có thể chứa dữ liệu riêng tư)</label></p>
<button id="run">Phân tích</button> <button id="save" disabled>Lưu JSON</button>
<p id="status" role="status">Chưa có ảnh.</p><pre id="result"></pre>
<small>Chỉ phân tích tệp và đặc trưng mô tả. Các thí nghiệm VAE/inversion dùng CLI.</small>
</section><script nonce="__NONCE__">
const $=id=>document.getElementById(id);let report=null;
$('run').onclick=async()=>{const file=$('file').files[0];report=null;$('save').disabled=true;
$('result').textContent='';if(!file||file.size>26214400){$('status').textContent='Tệp thiếu hoặc quá lớn.';return}
$('run').disabled=true;$('status').textContent='Đang phân tích...';
try{const res=await fetch('/inspect',{method:'POST',headers:{'Content-Type':'application/octet-stream',
'X-Local-Token':'__TOKEN__','X-Include-Metadata':$('raw').checked?'1':'0'},body:file});
const body=await res.json();if(!res.ok)throw Error('Yêu cầu không hợp lệ.');
report=body;$('result').textContent=JSON.stringify(body,null,2);
$('status').textContent=body.status==='ok'?'Đã phân tích. Cần chuyên gia xem xét.':'Tệp bị từ chối.';
$('save').disabled=false;}catch(e){$('status').textContent='Không thể phân tích tệp.';}
finally{$('run').disabled=false;}};
$('save').onclick=()=>{if(!report)return;const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
const a=document.createElement('a');a.href=url;a.download='aletheiatrace-report.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
</script></html>"""


class LocalServer(HTTPServer):
    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.token = secrets.token_urlsafe(32)
        self.nonce = secrets.token_urlsafe(24)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.host_header = f"127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *args):
        pass

    def send_body(self, code: int, data: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; "
                         f"script-src 'nonce-{self.server.nonce}'; connect-src 'self'; "
                         "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def respond(self, code: int, body: dict):
        self.send_body(code, json.dumps(body, allow_nan=False).encode(), "application/json")

    def valid_host(self):
        return self.headers.get("Host") == self.server.host_header

    def do_GET(self):
        if not self.valid_host() or self.path != "/":
            self.respond(404, {"error": "not found"})
            return
        page = PAGE.replace("__TOKEN__", self.server.token).replace("__NONCE__", self.server.nonce)
        self.send_body(200, page.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        if (not self.valid_host() or self.path != "/inspect"
                or self.headers.get("Origin") != self.server.origin
                or not secrets.compare_digest(self.headers.get("X-Local-Token", ""), self.server.token)):
            self.respond(403, {"error": "forbidden"})
            return
        try:
            lengths = self.headers.get_all("Content-Length") or []
            length = int(lengths[0]) if len(lengths) == 1 else 0
            if (not 0 < length <= MAX_BYTES or self.headers.get("Transfer-Encoding")
                    or self.headers.get("Content-Type") != "application/octet-stream"):
                self.respond(400, {"error": "invalid request"})
                return
            data = self.rfile.read(length)
            if len(data) != length:
                self.respond(400, {"error": "incomplete upload"})
                return
            with tempfile.TemporaryDirectory(prefix="aletheia-") as folder:
                p = Path(folder) / "input.bin"
                p.write_bytes(data)
                report = inspect_image(p, self.headers.get("X-Include-Metadata") == "1")
            self.respond(200, report)
        except (OSError, ValueError, TypeError):
            self.respond(400, {"error": "input rejected"})


def main():
    p = argparse.ArgumentParser(description="Loopback-only local forensic UI")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("port must be between 1024 and 65535")
    with LocalServer(args.port) as server:
        print("Open " + server.origin + " in your local browser. Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
