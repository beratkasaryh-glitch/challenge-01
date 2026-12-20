#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). İnternet bağlantısı olmadan çalışır.
#
# Modeli test-seti/ altındaki gerçek kamera görüntüleriyle TIDL hızlandırıcısında çalıştırır
# ve $CIKTI_DIZINI/sonuc.json dosyasını yazar. Başarım metriği: boya oranlarındaki
# ortalama mutlak hata (MAE, yüzde puanı; düşük daha iyi).
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json"
