"""test-seti/ ile modeli değerlendirir ve sonuc.json yazar (degerlendir.sh çağırır).

test-seti/
  goruntuler/<ad>.png    kartın kamerasıyla çekilmiş, kırpılmış kare görüntüler
  etiketler.csv          ad,sari,kirmizi,mavi,beyaz  (oranlar, toplamı 1)

Başarım metriği: MAE (ortalama mutlak hata, yüzde puanı). Tahmin edilen ve gerçek boya
oranları arasındaki farkın 4 renk ve tüm örnekler üzerindeki ortalamasıdır.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

import ortak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız CPU kullan")
    a = ap.parse_args()

    test = Path(a.test_seti)
    etiketler = {}
    with open(test / "etiketler.csv", newline="", encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            etiketler[satir["ad"]] = np.array([float(satir[r]) for r in ortak.RENK_ADLARI])

    oturum = ortak.oturum_ac(hizlandirici=not a.cpu)
    saglayici = oturum.get_providers()[0]
    print(f"Çalıştırma sağlayıcısı: {saglayici}")

    hatalar, sureler = [], []
    ornekler = sorted(etiketler)
    # Isınma: ilk çalıştırmalar ölçüme katılmaz
    ilk = cv2.imread(str(test / "goruntuler" / f"{ornekler[0]}.png"))
    for _ in range(3):
        ortak.tahmin_et(oturum, ortak.on_isle(ilk))

    tahminler = {}
    for ad in ornekler:
        bgr = cv2.imread(str(test / "goruntuler" / f"{ad}.png"))
        if bgr is None:
            raise SystemExit(f"Görüntü okunamadı: {ad}.png")
        t0 = time.perf_counter()
        p = ortak.tahmin_et(oturum, ortak.on_isle(bgr))
        sureler.append((time.perf_counter() - t0) * 1000)
        hatalar.append(np.abs(p - etiketler[ad]))
        tahminler[ad] = [round(float(v), 4) for v in p]

    hatalar = np.array(hatalar) * 100
    sureler = np.array(sureler)
    sonuc = {
        "metrik_adi": "MAE (yuzde puani, dusuk daha iyi)",
        "metrik_degeri": round(float(hatalar.mean()), 3),
        "fps": round(float(1000 / sureler.mean()), 1),
        "gecikme_ort_ms": round(float(sureler.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": {
            **{f"mae_{r}": round(float(hatalar[:, i].mean()), 3) for i, r in enumerate(ortak.RENK_ADLARI)},
            "en_buyuk_hata_5_puan_alti_orani": round(float((hatalar.max(1) < 5).mean()), 3),
            "en_buyuk_hata_10_puan_alti_orani": round(float((hatalar.max(1) < 10).mean()), 3),
        },
    }
    cikti = Path(a.sonuc)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (cikti.parent / "tahminler.json").write_text(json.dumps(tahminler, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
