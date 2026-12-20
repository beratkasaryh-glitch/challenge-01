"""Canlı uygulama: kameradan gelen görüntüdeki rengin boya tarifini gerçek zamanlı tahmin eder.

Kartta (root olarak, Edge AI ortamı yüklüyken):
    sudo su
    source /opt/t3-edgeai-env
    python3 src/canli.py                 # MIPI CSI IMX219 kamera
    python3 src/canli.py --kamera 0      # USB kamera /dev/video0
    python3 src/canli.py --cpu           # hızlandırıcısız karşılaştırma

Sonra aynı ağdaki bir bilgisayarın tarayıcısında: http://<kartin-ip-adresi>:8000/
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

import ortak
from kamera import kamera_ac
from web import Yayin

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<title>Boya Tarifi - T3 Gemstone O1</title>
<style>
body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;display:flex;gap:24px;
padding:24px;flex-wrap:wrap;justify-content:center}
img{max-width:min(90vw,800px);border-radius:8px}
#panel{min-width:320px} h1{font-size:22px;margin:0 0 12px}
.satir{display:flex;align-items:center;gap:10px;margin:10px 0;font-size:20px}
.ad{width:80px}.cubuk{height:26px;border-radius:4px;transition:width .2s}
.yuzde{width:60px;text-align:right;font-variant-numeric:tabular-nums}
#ornek{width:120px;height:120px;border-radius:8px;border:2px solid #444;margin:12px 0}
small{color:#999}
</style></head><body>
<img src="/akis" alt="Kamera">
<div id="panel"><h1>Bu rengi elde etmek icin karistir:</h1><div id="satirlar"></div>
<div>Algilanan renk:</div><div id="ornek"></div><small id="bilgi"></small></div>
<script>
const R=[["Sari","#fad200"],["Kirmizi","#e62828"],["Mavi","#1428a0"],["Beyaz","#ebebeb"]];
const s=document.getElementById("satirlar");
s.innerHTML=R.map(([a,c],i)=>`<div class="satir"><span class="ad">${a}</span>
<span class="yuzde" id="y${i}"></span><div class="cubuk" id="c${i}" style="background:${c}"></div></div>`).join("");
async function g(){try{const d=await (await fetch("/durum")).json();
(d.oranlar||[]).forEach((v,i)=>{document.getElementById("y"+i).textContent="%"+Math.round(v*100);
document.getElementById("c"+i).style.width=(v*220)+"px"});
if(d.renk)document.getElementById("ornek").style.background=d.renk;
document.getElementById("bilgi").textContent=`${d.saglayici||""} | ${(d.fps||0).toFixed(1)} FPS | cikarim ${(d.ms||0).toFixed(1)} ms`;
}catch(e){} setTimeout(g,150)} g();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", default="imx219", help="imx219 (MIPI CSI) ya da USB kamera numarası")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız CPU kullan")
    ap.add_argument("--yumusatma", type=float, default=0.6, help="0-1; tahminleri zamanda yumuşatır")
    ap.add_argument("--dondur", type=int, default=0, choices=(0, 90, 180, 270),
                    help="kamera görüntüsünü saat yönünde döndür (derece)")
    ap.add_argument("--ayna", action="store_true", help="görüntüyü yatayda ayna gibi çevir")
    ap.add_argument("--yakinlik", type=float, default=0.75,
                    help="analiz kutusunun görüntüye oranı (0.3-1.0); küçük değer = daha yakın")
    a = ap.parse_args()

    oturum = ortak.oturum_ac(hizlandirici=not a.cpu)
    saglayici = oturum.get_providers()[0]
    print(f"Çalıştırma sağlayıcısı: {saglayici}")

    kamera = kamera_ac(a.kamera)

    yayin = Yayin()
    yayin.sayfalar["/"] = lambda: ("text/html; charset=utf-8", SAYFA.encode())
    yayin.baslat(a.port)
    print(f"Tarayıcıda açın: http://<kartin-ip-adresi>:{a.port}/   (durdurmak için Ctrl+C)")

    ortalama = None
    t_onceki, fps = time.perf_counter(), 0.0
    while True:
        ok, kare = kamera.read()
        if not ok:
            time.sleep(0.01)
            continue
        if a.dondur:
            kare = cv2.rotate(kare, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                     270: cv2.ROTATE_90_COUNTERCLOCKWISE}[a.dondur])
        if a.ayna:
            kare = cv2.flip(kare, 1)
        kare = np.ascontiguousarray(kare)
        kirpik = ortak.kare_kirp(kare, oran=min(max(a.yakinlik, 0.3), 1.0))
        t0 = time.perf_counter()
        p = ortak.tahmin_et(oturum, ortak.on_isle(kirpik))
        ms = (time.perf_counter() - t0) * 1000
        ortalama = p if ortalama is None else a.yumusatma * ortalama + (1 - a.yumusatma) * p

        # Görüntü üzerine hedef kutusu ve tarif
        h, w = kare.shape[:2]
        k = kirpik.shape[0]
        y0, x0 = (h - k) // 2, (w - k) // 2
        cv2.rectangle(kare, (x0, y0), (x0 + k, y0 + k), (255, 255, 255), 2)
        merkez = kirpik[k // 3:2 * k // 3, k // 3:2 * k // 3].reshape(-1, 3).mean(0)
        for i, (ad, v) in enumerate(zip(ortak.RENK_GORUNEN, ortalama)):
            y = 24 + i * 26
            cv2.rectangle(kare, (10, y - 16), (10 + int(v * 200), y + 4), ortak.RENK_BGR[i], -1)
            cv2.putText(kare, f"{ad} %{round(v * 100)}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0) if i in (0, 3) else (255, 255, 255), 1, cv2.LINE_AA)
        simdi = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(simdi - t_onceki, 1e-6)
        t_onceki = simdi
        cv2.putText(kare, f"{fps:.1f} FPS  {ms:.1f} ms  {saglayici.replace('ExecutionProvider', '')}",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        _, jpeg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yayin.kare_koy(jpeg.tobytes())
        b, g, r = (int(c) for c in merkez)
        yayin.durum_koy({"oranlar": [float(v) for v in ortalama], "renk": f"rgb({r},{g},{b})",
                         "fps": fps, "ms": ms, "saglayici": saglayici})


if __name__ == "__main__":
    main()
