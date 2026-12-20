# Boya Tarifi: Kameradan Renk Karışımı Tahmini

Kartın kamerasının gördüğü rengin sarı, kırmızı, mavi ve beyaz boyalardan hangi oranlarda karıştırılarak elde
edileceğini, T3-GEM-O1'in yapay zekâ hızlandırıcısında gerçek zamanlı tahmin eden uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Bir ressam, öğrenci ya da tadilat ustası, gördüğü bir rengi (bir duvar, bir kumaş, bir tablo) elindeki temel
boyalarla yeniden elde etmek istediğinde deneme yanılma yapar ve boya israf eder. Boya karışımı doğrusal değildir:
sarı ile maviyi karıştırınca RGB değerlerinin ortalaması değil yeşil çıkar. Ayrıca kameranın gördüğü renk ortamın
ışığına, beyaz dengesine ve kameranın kendi renk işlemesine göre değişir. Bu yüzden basit bir RGB dönüşümü yerine,
görüntüden karışım oranlarını öğrenen bir model gerekir.

Uygulama kart üzerinde (uçta) çalışır, çünkü:
- Atölye, şantiye ya da sınıf gibi internetin olmadığı ya da güvenilmez olduğu yerlerde kullanılabilmelidir.
- Kullanıcı kamerayı gezdirirken tarif anında güncellenmelidir. Model kartta 4 ms'de çalışır, buluta gidip gelme
  gecikmesi yoktur.
- Görüntü cihazdan dışarı çıkmaz.

## Donanım düzeneği

- **Kart:** T3-GEM-O1
- **Kamera:** IMX219 sensörlü, geniş açı lensli MIPI CSI kamera; 15–22 pin dönüştürücü FFC kablo ile kartın
  **CSI/DSI J11** konnektörüne bağlı (`k3-am67a-t3-gem-o1-csi0-imx219.dtbo` overlay'i).
- **Görüntü yolu:** Sensör (Bayer, 1920×1080) → kartın ISP'si (`tiovxisp`, TI DCC ayar dosyaları) → ölçekleyici
  (`tiovxmultiscaler`, 640×480) → uygulama.
- **Arayüz:** Kartın ekranı olmadığı için uygulama, aynı ağdaki (ya da USB-C üzerinden bağlı) bir bilgisayarın
  tarayıcısında canlı görüntü ve tarif çubukları gösteren küçük bir web sunucusu çalıştırır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Ek Python ya da sistem paketi
gerekmez (`requirements.txt` ve `apt.txt` boştur). Model ve TIDL için derlenmiş dosyalar repoda, `model/`
altındadır.

```bash
# Kamera için (yalnızca canlı uygulama; değerlendirme kamera gerektirmez):
# /boot/uEnv.txt dosyasındaki overlays= satırına k3-am67a-t3-gem-o1-csi0-imx219.dtbo eklenir ve kart
# yeniden başlatılır. Kamera kart kapalıyken J11 konnektörüne takılmalıdır.

# Canlı uygulama (kartta, takım klasöründe)
sudo su -c "source /opt/t3-edgeai-env && python3 src/canli.py"
# Ardından tarayıcıda: http://<kartin-ip-adresi>:8000/   (USB-C bağlantısında: http://192.168.7.2:8000/)

# Yalnız CPU ile karşılaştırma
sudo su -c "source /opt/t3-edgeai-env && python3 src/canli.py --cpu"

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim huma
```

## Model

- **Mimari:** Probleme özel tasarlanmış küçük bir evrişimli sinir ağı (`training/egit.py`, `RenkTarifiAgi`).
  Girdi 128×128 RGB; 8 adet 3×3 evrişim + BatchNorm + ReLU bloğu (24→48→96→128 kanal, 5 kez adım 2 ile
  küçültme), küresel ortalama havuzlama, 2 tam bağlı katman ve softmax. 437.612 parametre. Çıktı, toplamı 1
  olan 4 oran: sarı, kırmızı, mavi, beyaz. Girdi ölçeklemesi (÷255) model içindedir.
- **Neden nesne tespit modeli (YOLO vb.) değil:** Problem bir nesneyi bulmak değil, görüntüden sayısal oranlar
  tahmin etmektir (regresyon). Bu yüzden hazır bir tespit modeli yerine, yalnızca TIDL'in desteklediği
  katmanlardan oluşan ve hızlandırıcıya tamamen sığan küçük bir model tasarlandı.
- **Model biçimi:** ONNX (`model/renk_tarifi.onnx`) + TIDL derlenmiş dosyaları (`model/artifacts/`).
- **Görev türü:** Regresyon (karışım oranı tahmini).
- **Başarım metriği ve gerekçesi:** **MAE (ortalama mutlak hata, yüzde puanı)**, yani tahmin edilen ve gerçek
  boya oranları arasındaki farkın 4 renk ve tüm örnekler üzerindeki ortalaması. Kullanıcı tarifi "yüzde" olarak
  okuduğu için hata da doğrudan yüzde puanıyla anlaşılır: MAE 5, her boyanın oranında ortalama ±5 puanlık sapma
  demektir. Ek olarak renk başına MAE ve "en büyük hatası 5 / 10 puanın altında kalan örnek oranı" raporlanır.
- **Eğitim verisi (iki kaynak):**
  1. **Sentetik veri:** [Mixbox](https://github.com/scrtwpns/mixbox) (Kubelka-Munk tabanlı pigment karışım modeli)
     ile rastgele 4 renkli karışımlar hesaplanır ve kameranın göreceği sahneye çizilir: beyaz bir zemin üzerinde
     renkli bir kare. Gerçek kamerada karşılaşılan değişkenler rastgele eklenir: beyaz dengesi, pozlama, gama,
     kamera renk matrisi, ışık eğimi, vinyet, bulanıklık, gürültü, döndürme/ölçek, JPEG ve kameranın ISP'sinde
     gözlenen soluklaşma (doygunluk ve kontrast düşüşü). Her epokta 40.000 yeni örnek üretilir
     (`training/sentetik.py`). Etiketler üretim sırasında kesin olarak bilinir.
  2. **Kendi topladığımız gerçek veri:** Kartın kendi kamerasıyla çekilmiş 900 görüntü. Mixbox ile hesaplanan
     300 farklı karışımın rengi bilgisayar ekranında gösterilir ve kart, tarayıcıdan gelen onaydan sonra her rengi
     otomatik olarak çekip tarifiyle etiketler (`src/test_seti_cek.py`). 300 tarif üç farklı koşulda çekildi:
     oda ışığı, farklı kamera konumu ve ekran parlaklığı, farklı ışık kaynağı. Bu veri, sentetik veri ile gerçek
     kamera arasındaki farkı kapatmak için ince ayarda kullanıldı. Veri seti paylaşılmamıştır.
- **Test verisi:** `test-seti/` klasöründe, kartın kamerasıyla aynı yöntemle çekilmiş **100 görüntü**
  (`goruntuler/*.png`, 256×256) ve etiketleri (`etiketler.csv`: `ad,sari,kirmizi,mavi,beyaz`). Test tarifleri
  (`src/test_hedefleri.csv`) eğitim tariflerinden (`src/egitim_hedefleri.csv`) **tamamen ayrıdır**; iki listede
  ortak tarif yoktur. Test görüntüleri hiçbir eğitim ya da model seçimi adımında kullanılmamıştır.
- **Eğitim süreci:** Windows 11, NVIDIA RTX 4050 Laptop GPU, PyTorch 2.11 (CUDA 12.8).
  1. Sentetik veriyle 40 epok (AdamW, OneCycle, L1 kaybı; ~45 dk).
  2. Soluklaşma artırmasıyla 25 epok ince ayar (öğrenme oranı 5e-4; ~35 dk).
  3. Yığınların %40'ı gerçek görüntülerden gelecek şekilde 25 epok ince ayar. Gerçek görüntülere hafif geometrik
     ve parlaklık artırması uygulanır. Model seçimi, eğitimde kullanılmayan tariflerden ayrılmış gerçek doğrulama
     görüntülerine (%15) göre yapılır.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools **11_00_06_00** (kartın C7x yazılımıyla aynı ağ sürümü,
  0x20250429), x86 Ubuntu 22.04 üzerinde `training/derle.py`. 8 bit nicemleme, 64 sentetik kalibrasyon görüntüsü.
  Betik derlemeden sonra modeli bilgisayarda TIDL benzetimiyle de çalıştırıp kayan noktalı modelle karşılaştırır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin **22 düğümünün 22'si** C7x/MMA hızlandırıcısında çalışır
  (tek alt grafik). CPU'da kalan katman yoktur. Ön işleme (kare kırpma, 128×128'e küçültme) CPU'da, görüntü
  işleme (Bayer→renkli, beyaz dengesi, pozlama, ölçekleme) kartın ISP ve ölçekleyici donanımında yapılır.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan tasarlanıp eğitildi.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, TIDL hızlandırıcısında:

| | Değer |
|---|---|
| MAE (yüzde puanı) | **4,78** |
| MAE sarı / kırmızı / mavi / beyaz | 6,74 / 3,75 / 1,90 / 6,73 |
| En büyük hatası 5 / 10 puanın altında kalan örnek oranı | %34 / %65 |
| FPS (yalnız model, ön işleme dahil) | 239,9 |
| Gecikme ortalama / p95 (ms) | 4,17 / 4,26 |

**Gerçek veri toplamanın etkisi** (aynı test seti, TIDL):

| Model | MAE (puan) |
|---|---|
| Yalnız sentetik veri | 7,99 |
| Sentetik + kendi topladığımız gerçek veri | **4,78** |

**Hızlandırıcı ve CPU karşılaştırması** (aynı model, aynı test seti):

| | TIDL (C7x) | Yalnız CPU (Cortex-A53) |
|---|---|---|
| Gecikme ortalama / p95 (ms) | **4,17** / 4,26 | 24,08 / 26,88 |
| FPS | **239,9** | 41,5 |
| MAE (puan) | 4,78 | 4,70 |

Hızlandırıcı, aynı modeli CPU'ya göre **5,8 kat hızlı** çalıştırır. 8 bit nicemlemenin doğruluğa etkisi
ihmal edilebilir düzeydedir: TIDL (8 bit) ile CPU (32 bit kayan nokta) arasındaki MAE farkı 0,08 puandır.

Gerçek veriyle ince ayar, test hatasını 7,99'dan 4,78 puana düşürdü (%40 azalma). Ayrılmış gerçek doğrulama
görüntülerindeki hata 2,76 puandır. Test setindeki hatanın biraz daha yüksek olması, test setinin eğitim
oturumlarından farklı bir oturumda (farklı kamera konumu ve ışık) çekilmiş olmasından kaynaklanır.

### Geliştirme sırasında karşılaşılan sorunlar ve çözümleri
- **Kırmızı ve mavi kanalların yer değiştirmesi:** OpenCV'nin GStreamer aktarımıyla alınan karelerde kırmızı ve
  mavi kanallar yer değiştiriyordu (TI'ın `gst-launch` ile doğrudan aldığı görüntüler doğruydu). Test setindeki
  bilinen renklerle kamera değerleri karşılaştırılarak tespit edildi ve `src/kamera.py` içinde düzeltildi. Yalnızca
  bu düzeltme bile test MAE'sini 28,2'den 7,99 puana düşürdü.
- **Kameranın soluk renkleri:** Kullanılan geniş açılı IMX219 modülünün ve ISP ayarlarının renkleri soluklaştırdığı
  gözlendi. Sentetik veriye bu soluklaşma eklendi ve gerçek veriyle ince ayar yapıldı.
- **TIDL sürüm uyuşmazlığı:** edgeai-tidl-tools 11_00_08_00 ile derlenen model kartta "Network version
  0x20250630, Expected 0x20250429" hatası verdi. Kartın C7x yazılımıyla eşleşen 11_00_06_00 sürümüyle derlendi.

### Sınırlar
- Sarı, kırmızı, mavi ve beyazla elde edilemeyen renkler (siyah, çok koyu tonlar, neon renkler) için model en
  yakın tarifi verir.
- Gerçek eğitim verisi ve test verisi bilgisayar ekranında gösterilen renklerden çekilmiştir. Ekran ışığı ile
  gerçek boya yüzeyinin yansıttığı ışık farklıdır. Gerçek boya örnekleriyle doğrulama ileride yapılacak işler
  arasındadır.

## Demo videosu

[Canlı demo videosu (YouTube)](https://youtu.be/OKudfmx2EoQ): T3-GEM-O1 üzerinde IMX219 kamerayla, TIDL hızlandırıcıda kesintisiz canlı çalışma (89 sn).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): geliştirme ortamının kurulumu, kod yazımı (eğitim, sentetik veri üretimi, TIDL derleme, kart
uygulaması, değerlendirme), hata ayıklama ve README taslağı için kullanıldı.

## Takım ve lisans

- **Takım:** huma
- **Takım Kaptanı:** beratkasaryh-glitch
- **Üyeler:** beratkasaryh-glitch,dogukanguv-del,furkankorkmaz67500-lgtm,mustafa03ayberk-design,mecubukcu
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - [Mixbox](https://github.com/scrtwpns/mixbox) (Secret Weapons), **CC BY-NC 4.0** (yalnızca ticari olmayan
    kullanım). Yalnızca eğitim verisi ve test hedef renkleri üretilirken kullanıldı; kartta çalışmaz.
  - PyTorch (BSD-3-Clause), ONNX (Apache 2.0), onnxsim (Apache 2.0), ONNX Runtime (MIT), OpenCV (Apache 2.0),
    NumPy (BSD-3-Clause)
  - Texas Instruments edgeai-tidl-tools ve TI Edge AI yazılımları (TI lisans koşulları)
  - Hazır model ya da hazır veri seti kullanılmamıştır.
