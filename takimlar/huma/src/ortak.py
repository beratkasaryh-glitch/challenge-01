"""Kart üzerinde çıkarım için ortak kod: model oturumu, ön işleme, son işleme."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RENK_ADLARI = ("sari", "kirmizi", "mavi", "beyaz")
RENK_GORUNEN = ("Sari", "Kirmizi", "Mavi", "Beyaz")
# Çubuk grafik renkleri (BGR)
RENK_BGR = ((0, 220, 250), (40, 40, 230), (160, 40, 20), (235, 235, 235))
GORUNTU_BOYUTU = 128

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "model" / "renk_tarifi.onnx"
ARTIFACTS = KOK / "model" / "artifacts"


def oturum_ac(hizlandirici: bool = True):
    """TIDL hızlandırıcılı (varsayılan) ya da yalnız CPU ONNX Runtime oturumu açar."""
    import onnxruntime as ort

    if hizlandirici and "TIDLExecutionProvider" in ort.get_available_providers():
        secenekler = {
            "artifacts_folder": str(ARTIFACTS),
            "platform": "J7",
            "version": "7.2",
            "debug_level": 0,
        }
        # AM67A'da iki C7x hızlandırıcı çekirdeği vardır (1 ve 2). Varsayılan 1'dir;
        # TIDL_CEKIRDEK=2 ile ikinci çekirdek seçilebilir.
        cekirdek = os.environ.get("TIDL_CEKIRDEK")
        if cekirdek:
            secenekler["core_number"] = int(cekirdek)
        tools = os.environ.get("TIDL_TOOLS_PATH")
        if tools:
            secenekler["tidl_tools_path"] = tools
        return ort.InferenceSession(str(MODEL), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[secenekler, {}], sess_options=ort.SessionOptions())
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def kare_kirp(bgr: np.ndarray, oran: float = 0.75) -> np.ndarray:
    """Kamera görüntüsünün ortasından kare bir bölge alır (hedef kutusu)."""
    h, w = bgr.shape[:2]
    k = int(min(h, w) * oran)
    y0, x0 = (h - k) // 2, (w - k) // 2
    return bgr[y0:y0 + k, x0:x0 + k]


def on_isle(bgr_kare: np.ndarray) -> np.ndarray:
    """BGR kare görüntüyü modelin girdisine çevirir: 1x3x128x128 float32, RGB, 0-255."""
    import cv2

    img = cv2.resize(bgr_kare, (GORUNTU_BOYUTU, GORUNTU_BOYUTU), interpolation=cv2.INTER_AREA)
    return img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32)


def tahmin_et(oturum, girdi: np.ndarray) -> np.ndarray:
    ad = oturum.get_inputs()[0].name
    p = np.asarray(oturum.run(None, {ad: girdi})[0][0], dtype=np.float64)
    p = np.clip(p, 0, None)
    return p / max(p.sum(), 1e-9)


def tarif_metni(oranlar: np.ndarray) -> str:
    return "  ".join(f"%{round(v * 100):d} {ad}" for ad, v in zip(RENK_GORUNEN, oranlar) if v >= 0.005)
