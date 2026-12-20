"""ONNX modelini T3-GEM-O1'in (AM67A) yapay zekâ hızlandırıcısı için TIDL ile derler.

Ubuntu 22.04 (x86) üzerinde, edgeai-tidl-tools 11_00_06_00 kurulu ortamda (kartın C7x yazılımıyla aynı ağ sürümü) çalışır:
    source ~/tidl1106/bin/activate
    cd ~/edgeai-tidl-tools-1106 && source ./setup_env.sh am67a && cd -
    python3 derle.py --model renk_tarifi.onnx --cikti artifacts

Ne yapar:
  1. Sentetik görüntülerle modeli TIDL'e derler (8 bit nicemleme için kalibrasyon dahil).
  2. Derlenen modeli bilgisayarda "kart benzetimi" modunda çalıştırıp, kayan noktalı ONNX
     modeliyle aynı görüntülerde karşılaştırır. Böylece nicemlemenin doğruluğa etkisi görülür.

Çıktı klasörü (artifacts/) karta kopyalanır; kartta TIDLExecutionProvider bu klasörü kullanır.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

import sentetik


def tidl_secenekleri(artifacts: Path, bit: int, kalibrasyon: int) -> dict:
    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil. Önce: cd ~/edgeai-tidl-tools && "
                         "source ./setup_env.sh am67a")
    return {
        "tidl_tools_path": tools,
        "artifacts_folder": str(artifacts),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": bit,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "deny_list": "",
        "accuracy_level": 1,
        "advanced_options:calibration_frames": kalibrasyon,
        "advanced_options:calibration_iterations": 5,
        "advanced_options:add_data_convert_ops": 3,
    }


def goruntuler(adet: int, tohum: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(tohum)
    xs, ys = [], []
    for _ in range(adet):
        img, w = sentetik.ornek_uret(rng)
        xs.append(img.transpose(2, 0, 1).astype(np.float32)[None])
        ys.append(w)
    return np.concatenate(xs), np.stack(ys)


def tahmin(sess: ort.InferenceSession, xs: np.ndarray) -> np.ndarray:
    ad = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {ad: x[None]})[0] for x in xs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="renk_tarifi.onnx")
    ap.add_argument("--cikti", default="artifacts")
    ap.add_argument("--bit", type=int, default=8, choices=(8, 16), help="nicemleme bit sayısı")
    ap.add_argument("--kalibrasyon", type=int, default=64, help="kalibrasyon görüntüsü sayısı")
    ap.add_argument("--test", type=int, default=300, help="karşılaştırma için görüntü sayısı")
    ap.add_argument("--karsilastir", action="store_true",
                    help="derlemeden, var olan artifacts ile yalnızca karşılaştırma yap")
    a = ap.parse_args()

    artifacts = Path(a.cikti).resolve()
    secenekler = tidl_secenekleri(artifacts, a.bit, a.kalibrasyon)
    so = ort.SessionOptions()

    if not a.karsilastir:
        if artifacts.exists():
            shutil.rmtree(artifacts)
        artifacts.mkdir(parents=True)
        # 1) Derleme: kalibrasyon görüntüleri modelden geçirilirken TIDL nicemleme aralıklarını öğrenir
        print(f"Derleniyor: {a.model} -> {artifacts} ({a.bit} bit, {a.kalibrasyon} kalibrasyon görüntüsü)")
        sess = ort.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                    provider_options=[secenekler, {}], sess_options=so)
        kal_x, _ = goruntuler(a.kalibrasyon, tohum=7)
        tahmin(sess, kal_x)
        del sess
        print("\nDerleme bitti. Oluşan dosyalar:")
        for f in sorted(artifacts.iterdir()):
            print("  ", f.name)
        izinli = artifacts / "allowedNode.txt"
        if izinli.exists():
            print("Hızlandırıcıya giden düğümler (allowedNode.txt):")
            print("   " + " ".join(izinli.read_text().split()))
        # TIDL, derleme ve benzetimi aynı işlemde yapınca çökebiliyor: karşılaştırmayı ayrı işlemde çalıştır
        komut = [sys.executable, __file__, "--model", a.model, "--cikti", a.cikti, "--bit", str(a.bit),
                 "--test", str(a.test), "--karsilastir"]
        raise SystemExit(subprocess.call(komut))

    # 2) Karşılaştırma: kayan noktalı model (CPU) ve derlenmiş model (TIDL benzetimi)
    test_x, test_y = goruntuler(a.test, tohum=2024)
    cpu = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    tidl = ort.InferenceSession(a.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[secenekler, {}], sess_options=so)
    p_cpu, p_tidl = tahmin(cpu, test_x), tahmin(tidl, test_x)
    mae_cpu = np.abs(p_cpu - test_y).mean() * 100
    mae_tidl = np.abs(p_tidl - test_y).mean() * 100
    fark = np.abs(p_cpu - p_tidl).mean() * 100
    print(f"\nSentetik test ({a.test} görüntü):")
    print(f"  Kayan noktalı model (CPU)  MAE = {mae_cpu:.2f} puan")
    print(f"  TIDL {a.bit} bit (benzetim)   MAE = {mae_tidl:.2f} puan")
    print(f"  İki model arasındaki ortalama fark = {fark:.2f} puan")


if __name__ == "__main__":
    main()
