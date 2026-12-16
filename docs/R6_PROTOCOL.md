# R6 — Nihai Deney Protokolü

Durum: **KİLİTLENDİ (protokol kilidi A)** · Model eğitimi yok · Final test skoru yok · R7 başlamadı

Bu belge `PROJECT_SCOPE.md` ve `REVISION_PLAN.md` ile hizalıdır. Kapsam sapması yoktur.

---

## 1. Girdi politikası (H4-SAFE kesin)

| Madde | Karar |
|---|---|
| Model metin alanı | Yalnız `email_without_url` |
| Hijyen | **H4-SAFE** (tüm modeller ve her iki protokolde aynı) |
| Ham CSV | Değiştirilmez |
| Metadata | Model özelliği olmaz |
| Benzerlik grupları | Orijinal ∪ H4 normalized+Word≥0.70+Char≥0.80 birleşik bileşenler |

Referans sayılar (hesap yerine kullanılır; üretim bunları doğrular):

- Ham: 18305 · Temsilci: 18302 (7220 legitimate / 11082 phishing)
- Birleşik grup: 18270 · Education: 3568 · Kalan: 14734

---

## 2. Üç model (zorunlu)

1. **Word TF-IDF + Logistic Regression** — word vektörizer yalnız kendi train’ine fit  
2. **Character TF-IDF + Linear SVM** — char vektörizer yalnız kendi train’ine fit  
3. **BERTurk** — doğrulanabilir pretrained checkpoint; görev-içi fine-tune

Word ve Character vektörizerleri **ayrıdır**; birbirinin vocabulary’sini paylaşmaz.

### Hiperparametre arama alanları (küçük; validation Macro-F1)

**Word TF-IDF + LR**

| Parametre | Adaylar |
|---|---|
| word n-gram | `(1,1)`, `(1,2)` |
| min_df | `2`, `5` |
| max_features | `50000`, `100000` |
| C | `0.25`, `1.0`, `4.0` |
| class_weight | `None`, `balanced` |

**Character TF-IDF + Linear SVM**

| Parametre | Adaylar |
|---|---|
| char n-gram | `(3,5)`, `(2,4)` |
| min_df | `2`, `5` |
| max_features | `80000`, `150000` |
| C | `0.25`, `1.0`, `4.0` |
| class_weight | `None`, `balanced` |

**BERTurk** (Intel i7-1255U · 15.69 GB RAM · NVIDIA MX550 2 GB)

| Parametre | Adaylar / sınır |
|---|---|
| checkpoint | `dbmdz/bert-base-turkish-cased` (doğrulanabilir; indirme R7+ / A2) |
| learning_rate | `2e-5`, `3e-5` |
| max_seq_length | `128`, `256` |
| train batch size | `4`, `8` |
| grad accumulation | `2`, `4` (efektif batch ≤ 16) |
| epochs | max `3` |
| early stopping | validation Macro-F1; patience `1` |

Donanım notu: 2 GB VRAM nedeniyle uzun sekans + büyük batch birlikte denenmez; OOM’da batch↓ / seq↓ / accum↑.

### Model seçim kuralı

1. Ana: validation **Macro-F1** (yüksek kazanır)  
2. Eşitlik (±1e-6): minority-class (phishing) F1  
3. Hâlâ eşit: daha düşük model karmaşıklığı (daha küçük max_features / daha kısa seq)  
4. Hâlâ eşit: daha küçük C / daha düşük LR  

Normal ve held-out seçimleri **bağımsızdır**.

---

## 3. Split’ler

`SPLIT_SEED = 42` (performansa göre değiştirilmez)

### 3.1 Normal

- Oranlar: train 0.70 / validation 0.15 / test 0.15  
- Tüm 18302 temsilci  
- Group-aware: aynı birleşik grup bölmeler arasında kesişmez  
- Deterministik stratum = `(primary_label, primary_sector)`; stratum içi seed’li karıştırma; kota açığına atama  

### 3.2 Education held-out

- Education’ın tamamı **test**  
- Kalan beş sektör: train 0.80 / validation 0.20  
- Education train/validation’a giremez  
- Held-out model seçimi yalnız bu validation ile  

### 3.3 Protokol ayrımı (D007)

- Normal checkpoint / TF-IDF vocab / tokenizer görev uyarlaması held-out’a aktarılmaz  
- BERTurk **genel** pretrained ağırlıkları ortak başlangıç olabilir  
- Bir protokolün final test skoru diğerinin tuning’ini etkilemez  
- Protokoller arası ortak temsilci evreni leakage sayılmaz; açıklanır  

---

## 4. Beş yüzeysel bozulma (zorunlu kapsam)

1. Türkçe karakter sadeleştirme  
2. Büyük/küçük harf değişimi  
3. Boşluk bozulmaları  
4. Noktalama bozulmaları  
5. Kontrollü yazım hataları  

**Kapsam dışı:** token karıştırma, paraphrase, URL enjeksiyonu, sektör-stili kaydırma.

Tasarım ayrıntıları: `results/r6/r6_perturbation_design.json` ve §7 aşağıda.
Bozulmalar modelden bağımsız üretilir; aynı protokolde üç model aynı bozulmuş girdileri görür.
Her yöntem ayrı uygulanır; zorunlu karma saldırı yok.
Tasarım/ayar final testte yapılmaz.

---

## 5. Test-time normalization (ayrı koşul)

- Duplicate-normalization ≠ H4-SAFE ≠ test-time normalization  
- Adaylar validation’da seçilir  
- Türkçe karakterlerin eksiksiz geri kazanımı **varsayılmaz**  
- Aynı eğitilmiş model: Clean / Perturbed / Perturbed+Norm  
- Norm için model yeniden eğitilmez  

---

## 6. İki kilit

### A — Protokol kilidi (R6 sonu) ✓ bu belge + `results/r6/r6_protocol_lock.json`

Girdi politikası, split manifestleri (yerel ID’ler), seed, modeller, HP alanları, seçim kuralı, bozulma tasarımları, norm adayları, metrikler, hata analizi protokolü.

### B — Final değerlendirme kilidi (final test skorları açılmadan)

Seçilen HP, checkpoint fingerprint, validation seçim kanıtı, kesin bozulma şiddetleri, kesin norm politikası, final eval config.

### R7–R13 güvenlik sırası

| Aşama | İzin |
|---|---|
| R7–R9 | train/validation; final test skorları **üretilmez** |
| Kilit B | zorunlu |
| R10 | temiz test skorları (kilit B sonrası) |
| R11–R13 | bozulma + norm; test skorları kilit B sonrası |

---

## 7. Bozulma şiddet çerçevesi (özet)

Her yöntem için düşük/orta/yüksek: birim+oran, uygulanabilir konumlar, etiket/anlam koruma, seed, değişmeyen örnek muhasebesi, gerçekleşen bozulma oranı, Türkçe Unicode. Belirsiz/anlam değiştiren işlem otomatik uygulanmaz. Ayrıntı makine config’te.

---

## 8. Metrikler ve hata analizi

- Ana: **Macro-F1**  
- Destek: per-class P/R/F1, Confusion Matrix, Support, Accuracy  
- Pozitif sınıf: **phishing**  
- CM etiket sırası sabit: `[legitimate, phishing]`  
- FP: legitimate→phishing · FN: phishing→legitimate  
- Clean→perturbed Macro-F1 düşüşü: **yüzde puan**  
- Norm sonrası geri kazanım ayrı  
- Normal vs held-out farkı yalnız sektöre bağlanmaz  
- FP/FN: gerçek hatalar + güvenli anonim kategoriler; uydurma yok  

---

## 9. A2 kabul kontrol listesi

`results/r6/A2_ACCEPTANCE_CHECKLIST.md`

A2 nihai PASS bu aşamada **ilan edilmez**.
