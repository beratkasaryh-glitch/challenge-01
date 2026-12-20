"""Gerçek test setini kartın kamerasıyla otomatik çeker.

Düzenek: Kartın kamerası bir bilgisayar ekranına bakar. Bilgisayarın tarayıcısında
http://<kartin-ip-adresi>:8000/hedef sayfası tam ekran açılır (F11). Betik, test_hedefleri.csv
dosyasındaki her boya tarifinin rengini (Mixbox ile hesaplanmış) sırayla ekranda gösterir,
tarayıcı rengi gösterdiğini bildirince kamerayla bir kare çeker ve etiketiyle kaydeder.

Eğitim yalnızca sentetik görüntülerle yapıldığından bu gerçek kamera görüntüleri eğitimde
hiç kullanılmaz; test verisi modele avantaj sağlamaz.

Kartta (root):
    python3 src/test_seti_cek.py --onek oda       # tavan ışığında
    python3 src/test_seti_cek.py --onek lamba     # masa lambasıyla
Her çekim test-seti/goruntuler/ altına <onek>_<no>.png yazar ve test-seti/etiketler.csv'ye ekler.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

import ortak
from kamera import kamera_ac
from web import Yayin

HEDEF_SAYFASI = """<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Hedef</title>
<style>html,body{margin:0;height:100%;background:#fff;cursor:none;overflow:hidden}
#kare{position:absolute;left:50%;top:50%;width:42vmin;height:42vmin;transform:translate(-50%,-50%);
background:#888}
#bilgi{position:absolute;left:10px;top:10px;font:16px system-ui;color:#000}
#onizleme{position:absolute;right:10px;bottom:10px;width:320px;border:2px solid #000}</style></head>
<body><div id="kare"></div><div id="bilgi">Hazirlaniyor...</div><img id="onizleme" src="/akis">
<script>
let son=-2;
async function g(){try{const d=await (await fetch("/durum")).json();
const k=document.getElementById("kare"), b=document.getElementById("bilgi"), o=document.getElementById("onizleme");
if(d.asama==="hazirlik"){b.textContent="Kamerayi beyaz alana hizalayin. Baslamaya "+d.kalan+" sn";o.style.display="block"}
else if(d.asama==="cekim"){o.style.display="none";b.textContent="";
 if(d.no!==son){k.style.background=d.renk;son=d.no;
  requestAnimationFrame(()=>requestAnimationFrame(()=>fetch("/onay?no="+d.no)));}}
else if(d.asama==="bitti"){b.textContent="Bitti: "+d.adet+" goruntu";o.style.display="block"}
}catch(e){} setTimeout(g,100)} g();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onek", required=True, help="ışık koşulunun adı (ör. oda, lamba); küçük harf")
    ap.add_argument("--kamera", default="imx219", help="imx219 (MIPI CSI) ya da USB kamera numarası")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--hazirlik", type=int, default=30, help="başlamadan önce hizalama süresi (sn)")
    ap.add_argument("--bekle", type=float, default=0.8, help="renk değiştikten sonra kameranın oturma süresi")
    ap.add_argument("--hedefler", default=str(Path(__file__).with_name("test_hedefleri.csv")))
    ap.add_argument("--test-seti", default=str(ortak.KOK / "test-seti"))
    a = ap.parse_args()

    with open(a.hedefler, newline="", encoding="utf-8") as f:
        hedefler = list(csv.DictReader(f))
    test = Path(a.test_seti)
    (test / "goruntuler").mkdir(parents=True, exist_ok=True)
    etiket_yolu = test / "etiketler.csv"
    yeni = not etiket_yolu.exists()

    kamera = kamera_ac(a.kamera)

    yayin = Yayin()
    yayin.sayfalar["/hedef"] = lambda: ("text/html; charset=utf-8", HEDEF_SAYFASI.encode())
    yayin.baslat(a.port)
    print(f"Bilgisayarda açın ve tam ekran yapın (F11): http://<kartin-ip-adresi>:{a.port}/hedef")

    def kare_al():
        ok, kare = kamera.read()
        if ok:
            onizleme = kare.copy()
            k = ortak.kare_kirp(kare).shape[0]
            h, w = kare.shape[:2]
            cv2.rectangle(onizleme, ((w - k) // 2, (h - k) // 2), ((w + k) // 2, (h + k) // 2), (0, 0, 255), 2)
            yayin.kare_koy(cv2.imencode(".jpg", onizleme)[1].tobytes())
        return ok, kare

    # Hizalama süresi: önizlemeye bakarak kamerayı ayarlayın (kırmızı kutu beyaz alanın içinde kalmalı)
    bitis = time.time() + a.hazirlik
    while time.time() < bitis:
        yayin.durum_koy({"asama": "hazirlik", "kalan": int(bitis - time.time())})
        kare_al()

    adet = 0
    with open(etiket_yolu, "a", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        if yeni:
            yaz.writerow(["ad", *ortak.RENK_ADLARI])
        for h in hedefler:
            no = int(h["no"])
            yayin.durum_koy({"asama": "cekim", "no": no, "renk": f"rgb({h['r']},{h['g']},{h['b']})"})
            son = time.time() + 10
            while yayin.son_onay != no and time.time() < son:
                kare_al()
            if yayin.son_onay != no:
                print(f"Uyarı: tarayıcı {no} numaralı hedefi onaylamadı, atlanıyor")
                continue
            son = time.time() + a.bekle
            while time.time() < son:  # tamponu boşalt, pozlama otursun
                kare_al()
            ok, kare = kare_al()
            if not ok:
                continue
            ad = f"{a.onek}_{no:03d}"
            kirpik = cv2.resize(ortak.kare_kirp(kare), (256, 256), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(test / "goruntuler" / f"{ad}.png"), kirpik)
            yaz.writerow([ad, *(h[r] for r in ortak.RENK_ADLARI)])
            f.flush()
            adet += 1
            print(f"\r{adet}/{len(hedefler)} {ad}", end="", flush=True)
    yayin.durum_koy({"asama": "bitti", "adet": adet})
    print(f"\n{adet} görüntü kaydedildi: {test}")
    time.sleep(2)


if __name__ == "__main__":
    main()
