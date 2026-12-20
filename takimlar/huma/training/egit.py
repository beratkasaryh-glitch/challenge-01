"""Boya tarifi modelini sentetik veriyle eğitir ve ONNX'e çevirir.

Kullanım (Windows, egitim ortamı etkinken, training/ klasöründe):
    python egit.py                      # tam eğitim (RTX 4050'de ~15-25 dk)
    python egit.py --hizli              # birkaç dakikalık deneme

Çıktılar (--cikti klasörü, varsayılan ../model/):
    renk_tarifi.pt     PyTorch ağırlıkları
    renk_tarifi.onnx   kart için ONNX modeli (girdi: 1x3x128x128 float, 0-255 RGB;
                       çıktı: 1x4 oran, sıra: sari kirmizi mavi beyaz)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import sentetik


# --------------------------------------------------------------------------- model


def blok(giris: int, cikis: int, adim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(giris, cikis, 3, adim, 1, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
    )


class RenkTarifiAgi(nn.Module):
    """TIDL hızlandırıcısının desteklediği katmanlardan oluşan küçük bir CNN.

    Girdi 0-255 aralığında RGB'dir; ölçekleme modelin içindedir, böylece kartta ön işleme
    gerekmez. Çıktı softmax ile oranlara (toplamı 1) çevrilir.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ozellik = nn.Sequential(
            blok(3, 24, 2),     # 64x64
            blok(24, 24, 1),
            blok(24, 48, 2),    # 32x32
            blok(48, 48, 1),
            blok(48, 96, 2),    # 16x16
            blok(96, 96, 1),
            blok(96, 128, 2),   # 8x8
            blok(128, 128, 2),  # 4x4
        )
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.bas = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * (1.0 / 255.0)
        return torch.softmax(self.bas(self.havuz(self.ozellik(x))), dim=1)


# --------------------------------------------------------------------------- veri


class SentetikVeri(Dataset):
    """Her çağrıda yeni bir sentetik örnek üretir (doğrulama için sabit tohum)."""

    def __init__(self, adet: int, tohum: int | None = None) -> None:
        self.adet = adet
        self.tohum = tohum

    def __len__(self) -> int:
        return self.adet

    def __getitem__(self, i: int):
        if self.tohum is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.tohum * 1_000_003 + i)
        img, w = sentetik.ornek_uret(rng)
        x = torch.from_numpy(img).permute(2, 0, 1).float()  # 3xHxW, 0-255
        return x, torch.from_numpy(w)


def gercek_veri_yukle(klasorler: list[str]) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Kartın kamerasıyla çekilmiş gerçek görüntüleri ve etiketlerini belleğe yükler.
    Her klasörde goruntuler/<ad>.png ve etiketler.csv (ad,sari,kirmizi,mavi,beyaz) bulunur."""
    import csv

    import cv2

    goruntuler, etiketler, tarifler = [], [], []
    for klasor in klasorler:
        k = Path(klasor)
        with open(k / "etiketler.csv", newline="", encoding="utf-8") as f:
            for satir in csv.DictReader(f):
                bgr = cv2.imread(str(k / "goruntuler" / f"{satir['ad']}.png"))
                if bgr is None:
                    continue
                w = np.array([float(satir[r]) for r in sentetik.RENK_ADLARI], np.float32)
                goruntuler.append(np.ascontiguousarray(bgr[..., ::-1]))
                etiketler.append(w)
                tarifler.append(",".join(f"{v:.2f}" for v in w))
    return goruntuler, etiketler, tarifler


def gercek_artir(img: np.ndarray, rng: np.random.Generator, artirma: bool) -> np.ndarray:
    """Gerçek görüntüye hafif geometrik ve fotometrik değişiklik uygular, 128x128'e küçültür."""
    import cv2

    if artirma:
        h = img.shape[0]
        M = cv2.getRotationMatrix2D((h / 2, h / 2), rng.uniform(-6, 6), rng.uniform(0.92, 1.08))
        M[:, 2] += rng.uniform(-8, 8, 2)
        img = cv2.warpAffine(img, M, (h, h), borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        f = img.astype(np.float32)
        f = f * rng.uniform(0.85, 1.15) * rng.uniform(0.95, 1.05, 3) + rng.uniform(-8, 8)
        img = np.clip(f, 0, 255).astype(np.uint8)
    return cv2.resize(img, (sentetik.GORUNTU_BOYUTU, sentetik.GORUNTU_BOYUTU), interpolation=cv2.INTER_AREA)


class KarmaVeri(Dataset):
    """Her örnek, gerçek_oran olasılıkla gerçek görüntülerden, kalanı sentetik üreticiden gelir."""

    def __init__(self, adet: int, goruntuler, etiketler, gercek_oran: float, artirma: bool = True,
                 tohum: int | None = None) -> None:
        self.adet, self.goruntuler, self.etiketler = adet, goruntuler, etiketler
        self.gercek_oran, self.artirma, self.tohum = gercek_oran, artirma, tohum

    def __len__(self) -> int:
        return self.adet

    def __getitem__(self, i: int):
        rng = np.random.default_rng(None if self.tohum is None else self.tohum * 1_000_003 + i)
        if self.goruntuler and (self.gercek_oran >= 1 or rng.random() < self.gercek_oran):
            j = i % len(self.goruntuler) if self.tohum is not None else int(rng.integers(len(self.goruntuler)))
            img, w = gercek_artir(self.goruntuler[j], rng, self.artirma), self.etiketler[j]
        else:
            img, w = sentetik.ornek_uret(rng)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
        return x, torch.from_numpy(w)


# --------------------------------------------------------------------------- eğitim


def degerlendir(model: nn.Module, yukleyici: DataLoader, cihaz: torch.device) -> tuple[float, np.ndarray]:
    """Ortalama mutlak hata (yüzde puanı), toplam ve renk başına."""
    model.eval()
    toplam = torch.zeros(4)
    n = 0
    with torch.no_grad():
        for x, y in yukleyici:
            p = model(x.to(cihaz, non_blocking=True)).cpu()
            toplam += (p - y).abs().sum(0)
            n += len(y)
    renk_basina = (toplam / n * 100).numpy()
    return float(renk_basina.mean()), renk_basina


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epok", type=int, default=40)
    ap.add_argument("--epok-basina-ornek", type=int, default=40_000)
    ap.add_argument("--dogrulama-ornek", type=int, default=4_000)
    ap.add_argument("--yigin", type=int, default=128)
    ap.add_argument("--isci", type=int, default=6, help="veri üreten işlemci çekirdeği sayısı")
    ap.add_argument("--cikti", default=str(Path(__file__).resolve().parent.parent / "model"))
    ap.add_argument("--hizli", action="store_true", help="kısa deneme eğitimi")
    ap.add_argument("--baslangic", default="", help="eğitime bu ağırlıklardan (.pt) devam et")
    ap.add_argument("--lr", type=float, default=2e-3, help="en yüksek öğrenme oranı")
    ap.add_argument("--gercek", nargs="*", default=[],
                    help="kartın kamerasıyla çekilmiş gerçek eğitim verisi klasörleri (test seti DEĞİL)")
    ap.add_argument("--gercek-oran", type=float, default=0.4, help="her yığındaki gerçek örnek oranı")
    a = ap.parse_args()
    if a.hizli:
        a.epok, a.epok_basina_ornek, a.dogrulama_ornek = 3, 4_000, 1_000

    torch.manual_seed(0)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz}" + (f" ({torch.cuda.get_device_name(0)})" if cihaz.type == "cuda" else ""))

    # Gerçek veri: tariflere göre %85 eğitim / %15 doğrulama (aynı tarif iki tarafa düşmez)
    g_egitim, e_egitim, g_dog, e_dog = [], [], [], []
    if a.gercek:
        goruntuler, etiketler, tarifler = gercek_veri_yukle(a.gercek)
        benzersiz = sorted(set(tarifler))
        rng = np.random.default_rng(42)
        dog_tarifleri = set(rng.choice(benzersiz, size=max(1, len(benzersiz) * 15 // 100), replace=False))
        for g, e, t in zip(goruntuler, etiketler, tarifler):
            (g_dog if t in dog_tarifleri else g_egitim).append(g)
            (e_dog if t in dog_tarifleri else e_egitim).append(e)
        print(f"Gerçek veri: {len(g_egitim)} eğitim, {len(g_dog)} doğrulama görüntüsü "
              f"({len(benzersiz)} farklı tarif)")

    egitim = DataLoader(KarmaVeri(a.epok_basina_ornek, g_egitim, e_egitim, a.gercek_oran),
                        batch_size=a.yigin, shuffle=False, num_workers=a.isci,
                        pin_memory=cihaz.type == "cuda", persistent_workers=a.isci > 0, drop_last=True)
    dogrulama = DataLoader(SentetikVeri(a.dogrulama_ornek, tohum=12345), batch_size=256,
                           num_workers=a.isci, persistent_workers=a.isci > 0)
    gercek_dog = None
    if g_dog:
        gercek_dog = DataLoader(KarmaVeri(len(g_dog), g_dog, e_dog, 1.0, artirma=False, tohum=1),
                                batch_size=256, num_workers=0)

    model = RenkTarifiAgi().to(cihaz)
    if a.baslangic:
        model.load_state_dict(torch.load(a.baslangic, map_location=cihaz))
        print(f"Başlangıç ağırlıkları: {a.baslangic}")
    print(f"Parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    adim_sayisi = a.epok * len(egitim)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=adim_sayisi, pct_start=0.1)

    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    en_iyi = float("inf")
    for epok in range(1, a.epok + 1):
        model.train()
        t0, kayip_top, n = time.time(), 0.0, 0
        for x, y in egitim:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            kayip = (model(x) - y).abs().mean()  # L1: doğrudan yüzde hatasını küçültür
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            zamanlayici.step()
            kayip_top += kayip.item() * len(y)
            n += len(y)
        mae, renk = degerlendir(model, dogrulama, cihaz)
        ek = ""
        secim = mae
        if gercek_dog is not None:  # gerçek veri varsa en iyi modeli gerçek doğrulamaya göre seç
            g_mae, g_renk = degerlendir(model, gercek_dog, cihaz)
            ek = f"  gerçek doğrulama MAE={g_mae:.2f}"
            secim = g_mae
        isaret = ""
        if secim < en_iyi:
            en_iyi = secim
            torch.save(model.state_dict(), cikti / "renk_tarifi_yeni.pt")
            isaret = "  * kaydedildi"
        renk_yazi = " ".join(f"{ad}={v:.2f}" for ad, v in zip(sentetik.RENK_ADLARI, renk))
        print(f"Epok {epok:2d}/{a.epok}  eğitim MAE={kayip_top / n * 100:.2f}  "
              f"doğrulama MAE={mae:.2f} puan ({renk_yazi}){ek}  {time.time() - t0:.0f} sn{isaret}")

    # En iyi modeli ONNX'e çevir
    import shutil
    shutil.move(str(cikti / "renk_tarifi_yeni.pt"), str(cikti / "renk_tarifi.pt"))
    model.load_state_dict(torch.load(cikti / "renk_tarifi.pt", map_location="cpu"))
    model = model.cpu().eval()
    ornek = torch.zeros(1, 3, sentetik.GORUNTU_BOYUTU, sentetik.GORUNTU_BOYUTU)
    onnx_yolu = cikti / "renk_tarifi.onnx"
    torch.onnx.export(model, ornek, str(onnx_yolu), input_names=["goruntu"], output_names=["oranlar"],
                      opset_version=11, dynamo=False)
    try:
        import onnx
        from onnxsim import simplify
        m, ok = simplify(onnx.load(str(onnx_yolu)))
        if ok:
            onnx.save(m, str(onnx_yolu))
    except ImportError:
        pass
    print(f"\nEn iyi {'gerçek ' if gercek_dog is not None else ''}doğrulama MAE: {en_iyi:.2f} puan")
    print(f"ONNX modeli: {onnx_yolu}")


if __name__ == "__main__":
    main()
