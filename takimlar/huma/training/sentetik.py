"""Sentetik eğitim verisi üretici.

Sarı, kırmızı, mavi ve beyaz boyaların rastgele oranlarda karışımını Mixbox (Kubelka-Munk
tabanlı pigment karışım modeli) ile hesaplar ve bu rengi, kameranın ekranda göreceği sahneye
benzeyen bir görüntüye çizer: beyaz bir panelin ortasında renkli bir kare.

Gerçek kamerada karşılaşılacak değişkenler rastgele eklenir:
  beyaz dengesi, pozlama, gama, kamera renk matrisi, ışık eğimi, vinyet, gürültü,
  bulanıklık, döndürme/ölçek/kaydırma ve JPEG sıkıştırması.

Model, renkli karenin çevresindeki beyaz alanı referans alarak ışık koşullarını
"düzeltmeyi" öğrenir.

Lisans notu: Mixbox CC BY-NC 4.0 (yalnızca ticari olmayan kullanım) lisanslıdır.
"""

from __future__ import annotations

import cv2
import mixbox
import numpy as np

# Sıra önemli: modelin çıktısı da bu sırada olur.
RENK_ADLARI = ("sari", "kirmizi", "mavi", "beyaz")
PIGMENTLER = {
    "sari": (254, 236, 0),     # Mixbox: Cadmium Yellow
    "kirmizi": (255, 39, 2),   # Mixbox: Cadmium Red
    "mavi": (25, 0, 89),       # Mixbox: Ultramarine Blue
    "beyaz": (255, 255, 255),  # Titanium White
}
_LATENT = np.array([mixbox.rgb_to_latent(PIGMENTLER[ad]) for ad in RENK_ADLARI], dtype=np.float64)

GORUNTU_BOYUTU = 128


def karisim_rengi(oranlar: np.ndarray) -> tuple[int, int, int]:
    """4 bileşenli oran vektörünün (toplamı 1) karışım rengini sRGB olarak döndürür."""
    z = np.asarray(oranlar, dtype=np.float64) @ _LATENT
    return tuple(mixbox.latent_to_rgb(z.tolist()))


def oran_ornekle(rng: np.random.Generator) -> np.ndarray:
    """Eğitim için çeşitli oran vektörleri üretir (yoğun, seyrek ve ızgara karışımları)."""
    secim = rng.random()
    if secim < 0.40:
        w = rng.dirichlet([1.0] * 4)
    elif secim < 0.70:
        w = rng.dirichlet([0.3] * 4)
    elif secim < 0.90:
        k = rng.integers(1, 4)  # 1-3 bileşen
        idx = rng.choice(4, size=k, replace=False)
        w = np.zeros(4)
        w[idx] = rng.dirichlet([1.0] * k)
    else:  # %5'lik ızgara: insanların gerçekte kullanacağı "yuvarlak" oranlar
        parca = rng.multinomial(20, rng.dirichlet([1.0] * 4))
        w = parca / 20.0
    return w.astype(np.float32)


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def sahne_ciz(renk: tuple[int, int, int], rng: np.random.Generator, artirma: bool = True) -> np.ndarray:
    """Verilen rengi kameranın göreceği sahneye çizer. Çıktı: 128x128x3 uint8, RGB."""
    S = 176  # döndürme/kırpma payı için büyük çiz, sonra küçült
    img = np.empty((S, S, 3), np.float32)

    # Arka plan (masa, ekran çerçevesi vb.)
    arka = rng.uniform(0.02, 0.45, 3) if artirma else np.array([0.1, 0.1, 0.1])
    img[:] = arka

    # Beyaz panel (ekranın beyaz kısmı ya da kâğıt)
    beyaz = np.ones(3) if not artirma else 1.0 - rng.uniform(0, 0.06, 3)
    m = int(S * (rng.uniform(0.02, 0.14) if artirma else 0.08))
    img[m:S - m, m:S - m] = beyaz

    # Renkli kare
    oran = rng.uniform(0.34, 0.58) if artirma else 0.46
    k = int(S * oran / 2)
    cx = S // 2 + (int(rng.integers(-8, 9)) if artirma else 0)
    cy = S // 2 + (int(rng.integers(-8, 9)) if artirma else 0)
    img[cy - k:cy + k, cx - k:cx + k] = np.array(renk, np.float32) / 255.0

    if not artirma:
        img = cv2.resize(img, (GORUNTU_BOYUTU, GORUNTU_BOYUTU), interpolation=cv2.INTER_AREA)
        return (img * 255 + 0.5).astype(np.uint8)

    # Geometri: döndürme, ölçek, kaydırma
    aci = rng.uniform(-10, 10)
    olcek = rng.uniform(0.9, 1.15)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), aci, olcek)
    M[:, 2] += rng.uniform(-6, 6, 2)
    img = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REFLECT)

    # Doğrusal ışık uzayında kamera etkileri
    lin = _srgb_to_lin(img)
    # Ekran parlaklığı / ışık şiddeti ve beyaz dengesi
    lin *= rng.uniform(0.45, 1.25)
    lin *= rng.uniform(0.72, 1.28, 3).astype(np.float32)
    # Kamera renk matrisi (sensör ile ekranın renk uzayı farkı)
    C = np.eye(3, dtype=np.float32) + rng.normal(0, 0.05, (3, 3)).astype(np.float32)
    C /= C.sum(axis=1, keepdims=True)
    lin = lin @ C.T
    # Işık eğimi ve vinyet
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S - 0.5
    egim = 1.0 + rng.uniform(-0.25, 0.25) * xx + rng.uniform(-0.25, 0.25) * yy
    vinyet = 1.0 - rng.uniform(0, 0.35) * (xx ** 2 + yy ** 2) * 2
    lin *= (egim * vinyet)[..., None]
    # Kontrast eğrisi (kameranın gama/ton eğrisi farkı)
    srgb = _lin_to_srgb(lin) ** rng.uniform(0.85, 1.18)

    # Kamera ISP'sinin soluklaştırması: doygunluk ve kontrast düşüşü, siyah seviyesi kalkması,
    # kanal başına küçük kaymalar (IMX219 + TI ISP görüntüsünde gözlendi)
    if rng.random() < 0.85:
        gri = srgb.mean(axis=2, keepdims=True)
        srgb = gri + rng.uniform(0.35, 1.1) * (srgb - gri)
        srgb = 0.5 + rng.uniform(0.6, 1.05) * (srgb - 0.5)
        srgb = srgb + rng.uniform(0.0, 0.08) + rng.uniform(-0.04, 0.04, 3).astype(np.float32)

    # Bulanıklık
    if rng.random() < 0.6:
        sigma = rng.uniform(0.3, 1.8)
        srgb = cv2.GaussianBlur(srgb, (0, 0), sigma)

    # Merkez kırpma ve küçültme
    p = (S - 152) // 2
    srgb = srgb[p:p + 152, p:p + 152]
    srgb = cv2.resize(srgb, (GORUNTU_BOYUTU, GORUNTU_BOYUTU), interpolation=cv2.INTER_AREA)

    # Sensör gürültüsü
    srgb = srgb + rng.normal(0, rng.uniform(0.0, 0.03), srgb.shape).astype(np.float32)
    out = (np.clip(srgb, 0, 1) * 255 + 0.5).astype(np.uint8)

    # JPEG sıkıştırması
    if rng.random() < 0.5:
        _, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 96))])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(out)


def ornek_uret(rng: np.random.Generator, artirma: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(görüntü HxWx3 uint8 RGB, oranlar [4] float32) döndürür."""
    w = oran_ornekle(rng)
    return sahne_ciz(karisim_rengi(w), rng, artirma), w


if __name__ == "__main__":
    # Örnek görüntülerden bir ızgara kaydeder: python sentetik.py
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="sentetik_ornekler.png")
    ap.add_argument("--adet", type=int, default=48)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.tohum)
    hucreler = []
    for _ in range(a.adet):
        img, w = ornek_uret(rng)
        img = cv2.copyMakeBorder(img, 0, 22, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        yazi = " ".join(f"{int(round(v * 100))}" for v in w)
        cv2.putText(img, yazi, (3, 143), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        hucreler.append(img)
    sutun = 8
    satirlar = [np.hstack(hucreler[i:i + sutun]) for i in range(0, len(hucreler), sutun)]
    cv2.imwrite(a.cikti, np.vstack(satirlar)[..., ::-1])
    print(f"{a.cikti} kaydedildi (etiket sırası: {' '.join(RENK_ADLARI)}, yüzde)")
