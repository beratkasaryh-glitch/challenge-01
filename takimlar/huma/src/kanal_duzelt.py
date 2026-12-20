"""Kanal düzeltmesinden ÖNCE çekilmiş görüntülerde kırmızı ve mavi kanalları yer değiştirir.

Kullanım (kartta):  python3 src/kanal_duzelt.py test-seti gercek-egitim
Her klasöre bir işaret dosyası (.kanal_duzeltildi) yazar; aynı klasör ikinci kez düzeltilmez.
"""

import sys
from pathlib import Path

import cv2

for klasor in sys.argv[1:]:
    k = Path(klasor)
    if not (k / "goruntuler").is_dir():
        print(f"{k}: klasör yok, atlanıyor")
        continue
    isaret = k / ".kanal_duzeltildi"
    if isaret.exists():
        print(f"{k}: zaten düzeltilmiş, atlanıyor")
        continue
    dosyalar = sorted((k / "goruntuler").glob("*.png"))
    for d in dosyalar:
        img = cv2.imread(str(d))
        cv2.imwrite(str(d), img[..., ::-1])
    isaret.write_text("kirmizi ve mavi kanallar yer degistirildi\n")
    print(f"{k}: {len(dosyalar)} görüntü düzeltildi")
