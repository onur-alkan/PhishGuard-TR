# OLTA-TR Veri Kaynağı ve Lisans Kaydı

## Veri Kümesi

Ad:
OLTA-TR: Open-access Labeled Turkish Anti-phishing Email Dataset

Repository:
Zenodo

Belirli sürüm DOI:
10.5281/zenodo.19472163

Concept DOI:
10.5281/zenodo.19472162

Sürüm:
v1

Yayın tarihi:
2026-06-03

Erişim:
Open access

## Lisans

Creative Commons Attribution 4.0 International (CC BY 4.0)

Açıklama:
CC BY 4.0 kapsamında veri yeniden kullanılabilir ve paylaşılabilir; uygun atıf yapılmalı, lisans bağlantısı belirtilmeli ve değişiklik yapıldıysa açıklanmalıdır.

Zenodo açıklamasındaki araştırma/eğitim amacı ifadesi veri kümesinin amaç beyanı olarak kaydedilmiştir. Projede kullanım akademik/eğitim amaçlıdır.

## Katkıda Bulunanlar

Zenodo metadata'sında bildirilen roller:

- Melike Akdağ (Data collector)
- Aliye Yeşim Yaman (Data collector)
- Özgü Özkan (Data collector)
- Nesil Bor (Data collector)
- Nergis Pervan Akman (Data manager)

## Resmi Dosyalar

- legitimate.csv
  Zenodo metadata boyutu: 8,648,748 byte
  Zenodo metadata MD5:
  7f8ae5b70a8cdaaa06838d39bdd9c663

- phishing.csv
  Zenodo metadata boyutu: 13,152,335 byte
  Zenodo metadata MD5:
  422006159092ef69d129d1f3c9ec0032

Önemli not:
Yukarıdaki boyut ve hash değerleri Zenodo metadata’sı ile uyumludur. Yerel ham dosya bütünlüğü R3 denetiminde doğrulanmıştır (legitimate.csv / phishing.csv boyut ve MD5 eşleşmesi). Ham CSV dosyaları git’e eklenmez (`.gitignore`).

Sektör metadata’sı:
OLTA-TR sektör alanı 6 sentetik sektör kategorisi içerir (Defense Industry, Education, Finance, Public Institutions, Retail, Technology). Bunlar gerçek dünya sektör etiketleri olarak yorumlanmamalıdır.

## Akademik Kaynak Durumu

2026 tarihli Nesil Bor yüksek lisans tezi OLTA-TR'yi kullanan/destekleyen akademik bir kaynaktır.

Başlık:
GENERATIVE LANGUAGE MODELS VERSUS ENCODER-BASED LANGUAGE MODELS FOR MULTILINGUAL PHISHING EMAIL DETECTION

Yazar:
Nesil Bor

Kurum:
Middle East Technical University

Tür:
M.S. Thesis

Yıl:
2026

Handle:
https://hdl.handle.net/11511/120718

Ancak:
- tez OLTA-TR'nin resmi veri kaydı değildir;
- OLTA-TR'ye özel ayrı bir hakemli dataset makalesi bu aşamada doğrulanmamıştır;
- veri kümesi için birincil kaynak Zenodo kaydıdır.

## R3’te tamamlanan doğrulamalar

- Yerel MD5 / boyut eşleşmesi (legitimate + phishing)
- Encoding (utf-8-sig) ve delimiter (`,`)
- Beklenen header / sütun sırası
- Satır sayıları: 7223 / 11082 (toplam 18305)
- `email_without_url` alanı ve temel uzunluk istatistikleri
- Sektör alanı varlığı; 6 sentetik kategori (değer frekansları allowlist ile)

## R3 sonrası / R4–R5’e bırakılanlar

- Exact / normalized duplicate
- Near-duplicate
- Leakage grupları ve temsilci seçimi
- Held-out sektör yapısal uygunluk (Education / D001)

## Erişim ve atıf

- Concept DOI: https://doi.org/10.5281/zenodo.19472162
- Version DOI: https://doi.org/10.5281/zenodo.19472163
- Lisans: https://creativecommons.org/licenses/by/4.0/
- Erişim: Zenodo open access indirme; ham CSV git’e eklenmez
