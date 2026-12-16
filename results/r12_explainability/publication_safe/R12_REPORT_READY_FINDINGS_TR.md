# R12 Rapor-Hazır Bulgular (Teknik kapanış)

Betimsel post-hoc çözümleme; birincil metrikler değişmez.

## İnceleme durumu
- **İnsan incelemesi:** PENDING (yapay zekâ incelemesi insan incelemesinin yerine geçmez).
- **YZ destekli örnek incelemesi:** tamamlandı (`reviewer_type=AI_ASSISTED`, ChatGPT, 2026-12-16); özel alanda.
- **Yayımlama incelemesi:** PENDING. Onaysız alıntılar kamuya açık dışa aktarımda yoktur.

## Amaçlı 16 örnek (genel performans değildir)
- Model: {'berturk': 8, 'word_tfidf_logreg': 4, 'char_tfidf_linearsvc': 4}
- Protokol: {'heldout': 7, 'normal': 9} (heldout tamamı BERTurk: True)
- Sınıf: {'legitimate': 11, 'phishing': 5}
- AI_review_status sayımları: {'TENTATIVE_SEMANTIC': 7, 'SUPPORTED_DESCRIPTIVE': 9}
- Doğru tahmin (örneklem içi): {'clean': '6/16', 'perturbed': '5/16', 'normalized': '6/16'}

- Doğrulanmış modeller arası uyuşmazlık (R12X018, kilitli vektörler): Aynı kilitli normal/clean kayıtta BERTurk phishing, Word LR legitimate tahmin etmiştir (Char SVM: legitimate). Bu, amaçlı örnek düzeyinde modeller arası uyuşmazlığın kilitli vektörlerle doğrulandığını gösterir; genel anlaşmazlık oranı değildir.

## Olgusal vs doğrulanmamış
- **SUPPORTED_DESCRIPTIVE**: kayıtlı geçiş–betim uyumu (bağımsız etiket doğrulaması değil).
- **TENTATIVE_SEMANTIC**: metin düzeyinde olası yorum; insan doğrulaması yok.
- **ADDITIONAL_EVIDENCE_REQUIRED**: desteklenmeyen iddia panelde olgu gibi sunulmamalı.

## Tokenizer (düzeltilmiş UNK)
UNK sayımı R12-F01 ile düzeltildi; sıfır-UNK iddiası geçersizdir. Ayrıntı: `R12_TOKENIZER_SUMMARY.csv` ve explainability raporu.

## Sınırlılıklar
- Katsayılar / tokenizer istatistikleri nedensel değildir.
- Regex maskeleme tam gizlilik denetimi değildir.
- Alıntılar özel alanda; lisans/gizlilik onayı olmadan yayımlanmaz.
