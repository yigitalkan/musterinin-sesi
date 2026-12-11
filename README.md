# Müşterinin Sesi

Kafe, restoran ve küçük işletmeler için ücretsiz, açık kaynak bir yorum inceleme aracı.
Müşteri yorumlarını yüklersin; hangi konuda övgü, hangi konuda şikâyet aldığını,
hangi ürününün nasıl karşılandığını ve zaman içinde neyin değiştiğini tek sayfada görürsün.

TÜBİTAK BİLGEM'in açık modeli **Bilge-Embedding-1B** ile, tamamen kendi bilgisayarında çalışır.
Yorumlar hiçbir yere gönderilmez. Bağımsız bir projedir; TÜBİTAK ya da TÜBİTAK BİLGEM tarafından onaylanmamış ve desteklenmemiştir.

Çevrimiçi tanıtım sayfası yalnızca uydurma yorumlu örnek kafeyi gösterir; gerçek inceleme için model kendi bilgisayarında çalışmalıdır.

## Çalıştırma

1. `site.bat` dosyasına çift tıkla.
2. Tarayıcıda sayfa açılır. Yorum dosyanı kutuya bırak ya da "Örnek kafeyle dene"ye bas.
3. Kapatmak için siyah pencereyi kapat.

## İlk kurulum (yeni bir bilgisayarda)

1. Anaconda kurulu olmalı. `kur.bat` dosyasına çift tıkla: "bilge" adında ayrı bir Python ortamı açar ve paketleri kurar.
2. bilge.gov.tr adresinden **Bilge-embedding-1B** modelini indir, bu klasörün içine `Bilge-embedding-1B` adıyla aç.
3. `site.bat` ile başlat.

Ekran kartı (NVIDIA, 4 GB ve üstü bellek) varsa model orada çalışır; yoksa işlemcide, daha yavaş çalışır.

## Hangi dosyaları okur

- **reviews.json**: Google'ın işletme sahibine verdiği dosya (takeout.google.com > Google İşletme Profili). Yorum tarihleri de içinde gelir.
- **.csv**: `yorum` adında bir sütun yeterli. `tarih` ve `puan` sütunları varsa onlar da kullanılır.
- **.txt**: her satıra bir yorum.
- **Google Haritalar'dan kopyalanan metin**: yorumlar sayfasını fareyle seçip kopyala, kutuya olduğu gibi yapıştır. Yorum yapanların adları ve işletmenin cevapları ayıklanır.

## Klasördeki dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `site.bat` | Siteyi başlatır |
| `kur.bat` | İlk kurulum: Python ortamı ve paketler |
| `sunucu.py` | Sayfayı gösterir, yüklenen dosyayı incelemeye gönderir |
| `cekirdek.py` | İncelemenin kendisi: konular, övgü/şikâyet, ürünler, zaman |
| `site/` | Sayfanın kendisi (tasarım ve yazı tipleri) |
| `demo_yorumlar.csv` | "Örnek kafeyle dene" düğmesinin kullandığı uydurma yorumlar |
| `gereksinimler.txt` | Gerekli Python paketlerinin listesi |
| `Bilge-embedding-1B/` | Model (ayrıca indirilir, 2,5 GB) |

## Bilinen sınırlar

- Övgü/şikâyet ayrımı otomatik yapılır ve yanılabilir; sonuçtaki örnek cümlelere bakarak kontrol et.
- Ürün dökümü kafe ve restoranlarda sık geçen ürün adlarını tanır; listede olmayan bir ürün görünmez.
- Bir cümlede birden fazla ürün geçiyorsa övgü ya da şikâyet hepsine yazılır.
- Zaman dökümü için yorumların tarihi gerekir.


## Model ve lisans

**Bilge ile geliştirilmiştir** — https://bilge.gov.tr/license

Bu proje, TÜBİTAK BİLGEM'in geliştirdiği açık model Bilge-Embedding-1B'yi kullanır (lisans: bilge-community-1.0). Model bu depoda yoktur; bilge.gov.tr adresinden indirilir.

Müşterinin Sesi bağımsız bir projedir. TÜBİTAK ya da TÜBİTAK BİLGEM tarafından onaylanmamış, desteklenmemiş, test edilmemiştir; ürettiği sonuçlar onların görüşü değildir.

Sonuçları bir yapay zekâ modeli üretir; yanlış, eksik ya da taraflı olabilir ve uzman tavsiyesinin yerine geçmez. İşe alma, işten çıkarma ya da çalışan değerlendirmesi gibi kararlarda tek başına kullanılmamalıdır.

## Ne kadar doğru

Tek bir berberin 72 gerçek yorumunda, modelin kararı yorumun yıldızıyla karşılaştırıldı:
1–2 yıldızlı 13 yorumun 13'ünde şikâyet bulundu; 5 yıldızlı 50 yorumun 2'sinde yanlış şikâyet alarmı verildi.
Bu küçük bir ölçümdür; eşikler bir restoran ve bir berberin yorumlarıyla ayarlandı, başka işletme türlerinde farklı çıkabilir.
Türkçe olmayan yorumlarda konular çoğunlukla bulunamaz. Sonuçlara bakarken müşterinin kendi cümlesini de oku.

## Yazı tipleri

Outfit, Zilla Slab ve DM Mono, SIL Open Font License ile dağıtılır.
