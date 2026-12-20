"""Kameranın ortadaki rengini R, G, B olarak sürekli yazdırır (kanal sırası kontrolü için).

Kartta (root):  python3 src/renk_kontrol.py
Ekranda ya da telefonda tam ekran KIRMIZI gösterin: R değeri en yüksek olmalı. MAVİ için B.
"""

import time

import ortak
from kamera import kamera_ac

kam = kamera_ac("imx219")
for _ in range(30):  # otomatik pozlama ve beyaz dengesi otursun
    kam.read()
print("Ortadaki renk (Ctrl+C ile çık):")
while True:
    ok, kare = kam.read()
    if not ok:
        continue
    k = ortak.kare_kirp(kare)
    n = k.shape[0]
    b, g, r = k[n // 3:2 * n // 3, n // 3:2 * n // 3].reshape(-1, 3).mean(0)
    baskin = max((r, "KIRMIZI"), (g, "YESIL"), (b, "MAVI"))[1]
    print(f"\rR={r:5.0f}  G={g:5.0f}  B={b:5.0f}   en baskın: {baskin:8s}", end="", flush=True)
    time.sleep(0.2)
