"""Bağımlılıksız küçük bir web sunucusu: kamera görüntüsünü (MJPEG) ve durum bilgisini yayınlar.

Kartın ekranı olmadığı için canlı görüntü, aynı ağdaki bir bilgisayarın tarayıcısından izlenir:
http://<kartin-ip-adresi>:8000/
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class Yayin:
    def __init__(self) -> None:
        self._kilit = threading.Lock()
        self._jpeg: bytes | None = None
        self._durum: dict = {}
        self.son_onay = -1  # test seti çekiminde tarayıcının gösterdiği son hedefin numarası
        self.sayfalar: dict[str, Callable[[], tuple[str, bytes]]] = {}

    def kare_koy(self, jpeg: bytes) -> None:
        with self._kilit:
            self._jpeg = jpeg

    def durum_koy(self, durum: dict) -> None:
        with self._kilit:
            self._durum = dict(durum)

    def kare(self) -> bytes | None:
        with self._kilit:
            return self._jpeg

    def durum(self) -> dict:
        with self._kilit:
            return dict(self._durum)

    def baslat(self, port: int = 8000) -> ThreadingHTTPServer:
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # konsolu kirletme
                pass

            def _gonder(self, tur: str, govde: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", tur)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(govde)))
                self.end_headers()
                self.wfile.write(govde)

            def do_GET(self) -> None:
                yol = self.path.split("?")[0]
                if yol == "/akis":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.end_headers()
                    try:
                        while True:
                            jpeg = yayin.kare()
                            if jpeg:
                                self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                            time.sleep(0.04)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif yol == "/onay":
                    sorgu = self.path.partition("?")[2]
                    try:
                        yayin.son_onay = int(dict(p.split("=", 1) for p in sorgu.split("&") if "=" in p)["no"])
                    except (KeyError, ValueError):
                        pass
                    self._gonder("text/plain", b"ok")
                elif yol == "/durum":
                    self._gonder("application/json", json.dumps(yayin.durum()).encode())
                elif yol in yayin.sayfalar:
                    tur, govde = yayin.sayfalar[yol]()
                    self._gonder(tur, govde)
                else:
                    self.send_error(404)

        sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()
        return sunucu
