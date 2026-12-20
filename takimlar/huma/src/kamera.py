"""Kamera okuma: MIPI CSI IMX219 (TI ISP üzerinden GStreamer) ya da USB kamera (V4L2).

IMX219 ham Bayer görüntü verir; renkli görüntü için kartın ISP'sinden (tiovxisp) geçmesi gerekir.
Bu modül, gerekiyorsa TI'ın setup_cameras.sh betiğini çalıştırarak kamera hattını ayarlar ve
kareleri BGR numpy dizisi olarak verir.

Kullanım:
    kam = kamera_ac("imx219")      # MIPI CSI kamera (varsayılan)
    kam = kamera_ac("0")           # USB kamera /dev/video0
    ok, kare = kam.read()
"""

from __future__ import annotations

import glob
import os
import re
import subprocess

import cv2
import numpy as np

KURULUM_BETIGI = "/opt/edgeai-gst-apps/scripts/setup_cameras.sh"
DCC_KLASORU = os.environ.get("IMX219_DCC", "/opt/imaging/imx219/linear")
VIDEO = "/dev/video-imx219-cam0"
SUBDEV = "/dev/v4l-imx219-subdev0"


def _kamera_hattini_hazirla() -> None:
    """setup_cameras.sh kamera hattını ayarlar ve /dev/video-imx219-cam0 kısa adlarını oluşturur.
    Kısa adlar yeniden başlatmada kaybolduğu için her açılışta gerekir."""
    if os.path.exists(VIDEO) and os.path.exists(SUBDEV):
        return
    if not os.path.exists(KURULUM_BETIGI):
        raise SystemExit(f"{KURULUM_BETIGI} bulunamadı. t3-gem-o1-edgeai paketi kurulu mu?")
    subprocess.run(["bash", KURULUM_BETIGI], check=False, stdout=subprocess.DEVNULL)
    if not (os.path.exists(VIDEO) and os.path.exists(SUBDEV)):
        raise SystemExit("IMX219 kamera bulunamadı. Kamera overlay'i (k3-am67a-t3-gem-o1-csi0-imx219.dtbo) "
                         "etkin mi, kamera kart kapalıyken J11'e doğru yönde takıldı mı? "
                         "'sudo dmesg | grep imx219' ile kontrol edin.")


def _sensor_bit_derinligi() -> int:
    """Sensörün media-ctl ile ayarlanmış biçimine göre 8 ya da 10 bit."""
    try:
        cikti = subprocess.run(["media-ctl", "-d", "/dev/media0", "-p"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 8
    m = re.search(r"imx219.*?fmt:SRGGB(\d+)_", cikti, re.S)
    return int(m.group(1)) if m else 8


def imx219_boru_hatti(genislik: int = 640, yukseklik: int = 480) -> str:
    _kamera_hattini_hazirla()
    if _sensor_bit_derinligi() == 10:
        bicim, msb = "rggb10", 9
        viss, aewb = "dcc_viss_10b_1920x1080.bin", "dcc_2a_10b_1920x1080.bin"
    else:  # setup_cameras.sh varsayılanı: 8 bit
        bicim, msb = "rggb", 7
        viss, aewb = "dcc_viss.bin", "dcc_2a.bin"
    return (
        f"v4l2src device={VIDEO} io-mode=5 ! "
        f"video/x-bayer, width=1920, height=1080, format={bicim} ! "
        f"tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI dcc-isp-file={DCC_KLASORU}/{viss} format-msb={msb} "
        f"sink_0::dcc-2a-file={DCC_KLASORU}/{aewb} sink_0::device={SUBDEV} ! "
        f"video/x-raw, format=NV12 ! "
        f"tiovxmultiscaler ! video/x-raw, width={genislik}, height={yukseklik} ! "
        f"videoconvert ! video/x-raw, format=BGR ! "
        f"appsink name=cikis drop=true max-buffers=2 sync=false"
    )


class _GiKamera:
    """OpenCV GStreamer desteği olmadan çalışan yedek okuyucu (PyGObject ile appsink)."""

    def __init__(self, boru_hatti: str) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.Gst = Gst
        self.boru = Gst.parse_launch(boru_hatti)
        self.cikis = self.boru.get_by_name("cikis")
        self.boru.set_state(Gst.State.PLAYING)

    def isOpened(self) -> bool:
        return True

    def read(self):
        ornek = self.cikis.emit("try-pull-sample", 2 * self.Gst.SECOND)
        if ornek is None:
            return False, None
        yapi = ornek.get_caps().get_structure(0)
        w, h = yapi.get_value("width"), yapi.get_value("height")
        tampon = ornek.get_buffer()
        ok, harita = tampon.map(self.Gst.MapFlags.READ)
        if not ok:
            return False, None
        try:
            kare = np.frombuffer(harita.data, np.uint8)[: w * h * 3].reshape(h, w, 3).copy()
        finally:
            tampon.unmap(harita)
        return True, kare

    def release(self) -> None:
        self.boru.set_state(self.Gst.State.NULL)


class _KanalDuzelt:
    """Bu kartta OpenCV'nin GStreamer aktarımında kırmızı ve mavi kanallar yer değiştiriyor
    (TI'ın gst-launch ile doğrudan aldığı JPEG'ler doğru, OpenCV'den gelen kareler ters).
    Kareleri gerçek BGR düzenine çevirir. KAMERA_KANAL_DUZELT=0 ile kapatılabilir."""

    def __init__(self, kam) -> None:
        self.kam = kam

    def isOpened(self) -> bool:
        return self.kam.isOpened()

    def read(self):
        ok, kare = self.kam.read()
        if ok and kare is not None:
            kare = np.ascontiguousarray(kare[..., ::-1])
        return ok, kare

    def release(self) -> None:
        self.kam.release()


def kamera_ac(kaynak: str = "imx219", genislik: int = 640, yukseklik: int = 480):
    if kaynak.lower() == "imx219":
        boru = imx219_boru_hatti(genislik, yukseklik)
        kam = None
        if re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()):
            kam = cv2.VideoCapture(boru, cv2.CAP_GSTREAMER)
            if not kam.isOpened():
                kam = None
        if kam is None:
            kam = _GiKamera(boru)
        if os.environ.get("KAMERA_KANAL_DUZELT", "1") != "0":
            kam = _KanalDuzelt(kam)
        return kam

    hedef = int(kaynak) if kaynak.isdigit() else kaynak
    kam = cv2.VideoCapture(hedef, cv2.CAP_V4L2)
    kam.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    kam.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    if not kam.isOpened():
        raise SystemExit(f"Kamera açılamadı: {kaynak}. 'ls /dev/video*' ile kontrol edin.")
    return kam
