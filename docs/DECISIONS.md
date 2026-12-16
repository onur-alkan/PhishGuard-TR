# Karar Günlüğü

## D001 - OLTA-TR sektör bilgisinin kullanılabilirliği

Tarih:
(İlk karar kaydında tarih alanı boş bırakılmıştır; uydurulmamıştır.)

Durum: KABUL

Çözüm tarihi:
25.11.2026

Konu: OLTA-TR veri kümesinde güvenilir sektör metadata'sının bulunup bulunmadığı ve held-out sektör deneyinin uygulanabilirliği.

İlk karar (tarihsel):
Veri incelenmeden karar verilmeyecek.

Kanıt:
R3 veri şeması denetimi,
R4 leakage politikası,
R5-A sektör metadata denetimi,
R5-B sektör karar doğrulaması.

Nihai karar:
OLTA-TR sector alanı yapısal olarak held-out sektör deneyini desteklemektedir.

Held-out sektör Education olarak seçilmiştir.

Seçim, model performansından bağımsız olarak yapılmıştır.

Education:
1444 legitimate
2124 phishing
3568 toplam kayıt
3560 benzerlik grubu
1436 azınlık sınıfı grubu

Kalan beş sektör:
5776 legitimate
8958 phishing
14734 toplam kayıt
14713 benzerlik grubu

Ortak benzerlik grubu:
0

Gerekçe:
Education, gerekli yapısal koşulları sağlamakta ve adaylar arasında azınlık sınıfı grup sayısı açısından ilk sırada bulunmaktadır.

Sınırlılık:
Bu karar yalnız OLTA-TR'nin mevcut sentetik sektör kategorileri ve doğrulanmış veri yapısı kapsamındadır.

Henüz gerçek split oluşturulmamıştır.

Etkilenen aşamalar:
R2, R3, R4, R5, R6, R14

## D002 - URL'siz e-posta metin alanının veri kümesinde doğrulanması

Tarih:
17.11.2026

Durum:
KABUL

Konu:
Proje girdisi olarak planlanan URL'siz e-posta gövdesinin OLTA-TR içinde gerçek bir alan olarak bulunup bulunmadığı.

Kanıt:
Hem legitimate.csv hem phishing.csv gerçek header'ında email_without_url sütunu bulunmaktadır. R3 veri şeması denetiminde doğrulanmıştır.

Karar:
email_without_url alanının veri kümesinde mevcut olduğu doğrulanmıştır.

Gerekçe:
Projenin başlangıç kapsamındaki "URL'siz Türkçe e-posta gövdesi" veri girdisi gerçek veri şemasıyla uyumludur.

Etkilenen aşamalar:
R6, R7, R8, R9 ve sonraki model değerlendirme aşamaları.

Önemli:
Bu kayıt alanın varlığını doğrular. Preprocessing / H4-SAFE dönüşümü D008 ile R6’da kilitlenmiştir.

Not (tarihsel, D002 kabul anı):
D002 kabul edildiğinde D001 henüz BEKLEMEDE idi; sector sütununun varlığı doğrulanmış, held-out yeterliliği henüz karara bağlanmamıştı.

Güncel durum (D001 çözümünden sonra):
D001 KABUL edilmiştir; held-out sektör Education seçilmiştir. Bu not D002’nin orijinal karar kapsamını değiştirmez.

## D008 - H4-SAFE girdi hijyeni politikasının kesinleştirilmesi

Tarih: 26.11.2026

Durum: KABUL

Konu:
Model girdisi metin hijyeni.

Kanıt:
A1 H4-SAFE aday denetimleri; F007 sınır düzeltmeleri; korpus dönüşüm eşdeğerliği; kullanıcı onayı (tercih edilen politika → R6 kesinleştirme).

Karar:
1. Model girdisi yalnız `email_without_url` alanından türetilir.
2. H4-SAFE dönüşümü bütün modeller ve her iki deney protokolünde aynı uygulanır.
3. Ham CSV dosyaları değiştirilmez; H4 yalnız türev/görünüm düzeyindedir.
4. Metadata alanları model özelliği olmaz.
5. Benzerlik grupları orijinal ∪ H4 kenar birleşiminden gelir.

Gerekçe:
Yüzeysel URL/placeholder artıklarının kontrollü temizliği; e-posta ve belirsiz domain koruması; idempotent dönüşüm.

Etkilenen aşamalar:
R6, R7, R8, R9, R10, R11, R12, R13, R14

## D003 - Exact ve normalized duplicate politikası

Tarih: 25.11.2026

Durum: KABUL

Konu:
Tekrar eden e-posta metinlerinin ele alınması.

Kanıt:
R4-A, R4-B ve R4-D audit sonuçları.

Karar:
Unicode NFC, whitespace collapse ve strip normalizasyonu altında aynı metne sahip, sınıf ve sektör açısından tutarlı kayıtlarda deterministik olarak tek temsilci tutulacaktır.

Exact duplicate kayıtlar ayrıca ikinci kez çıkarılmayacaktır.

Normalizasyon yalnız denetim ve gruplama amaçlıdır.

Temsilcinin orijinal email_without_url içeriği korunacaktır.

Ham CSV dosyaları değiştirilmeyecektir.

Gerekçe:
Çift sayımı önlemek, veri çeşitliliğini korumak ve potansiyel leakage riskini azaltmak.

Beklenen sonuç:
3 fazla legitimate kayıt dışarıda bırakılır. Temsilci veri toplamı 18302 olur.

Etkilenen aşamalar:
R5, R6, R7, R8, R9, R14

## D004 - Near-duplicate benzerlik politikası

Tarih: 25.11.2026

Durum: KABUL

Konu:
Metinsel olarak yüksek benzerlik gösteren kayıtların gruplandırılması.

Kanıt:
R4-C eşik duyarlılık analizi ve R4-D birleşim sonuçları.

Karar:
Word 3-gram set Jaccard >= 0.70
VEYA
Character 5-gram set Jaccard >= 0.80

koşulunu sağlayan kayıtlar arasında bağlantı kurulacaktır.

Normalized duplicate bağlantıları da dahil edilerek connected component grupları oluşturulacaktır.

Near-duplicate kayıtlar silinmeyecektir.

Eşikler keşifsel ve muhafazakâr gruplama amacıyla seçilmiştir.

Eşikler model skorlarına bakılarak seçilmemiştir.

Bu eşikler evrensel, optimal veya semantik benzerliği garanti eden eşikler değildir.

Bütün eşleşmelerin insan tarafından semantik doğrulaması yapılmış değildir.

Connected component grupları kesin duplicate veya kesin üretim şablonu grubu olarak tanımlanmayacaktır.

Gerekçe:
Potansiyel leakage riskini azaltırken veri çeşitliliğini korumak.

Etkilenen aşamalar:
R5, R6, R7, R8, R9, R14

## D005 - Grup tabanlı veri bölme zorunluluğu

Tarih: 25.11.2026

Durum: KABUL

Konu:
Train/validation/test veri sızıntısı kontrolü.

Kanıt:
R4-D leakage politika doğrulaması.

Karar:
Aynı benzerlik grubundaki kayıtlar farklı veri bölmelerine dağıtılmayacaktır.

R6'da bölmeler oluşturulduktan sonra:

train-validation grup kesişimi = 0
train-test grup kesişimi = 0
validation-test grup kesişimi = 0

koşulları otomatik olarak doğrulanacaktır.

Henüz split oluşturulmadığı için bu kontroller gerçekleştirilmiş gibi raporlanmayacaktır.

Gerekçe:
Yakın benzer metinlerin farklı veri bölmelerine dağıtılmasından kaynaklanabilecek performans yanılsamasını azaltmak.

Etkilenen aşamalar:
R6, R7, R8, R9, R10, R14

## D006 - Etiket ve sektör çelişkisi politikası

Tarih: 25.11.2026

Durum: KABUL

Konu:
Benzer metinler arasındaki sınıf ve sektör çelişkilerinin ele alınması.

Kanıt:
R4-A/B/C/D denetimleri.

Karar:
Sınıf veya sektör çelişkisi bulunan kayıtlar otomatik olarak yeniden etiketlenmeyecek veya silinmeyecektir.

Mevcut normalized duplicate gruplarında sınıf ve sektör çelişkisi bulunmamıştır.

İncelenen near-duplicate eşiklerinde cross-class ve cross-sector eşleşme 0'dır.

Bu sonuç tüm olası leakage risklerinin ortadan kalktığı anlamına gelmez.

Held-out sektör seçimi D001 ile Education olarak KABUL edilmiştir. D006’nın kapsamı etiket/sektör çelişkisi politikasıdır; D001 kararını yeniden açmaz.

Gerekçe:
Doğrulanmamış etiket değişikliklerini önlemek ve held-out deneyini bilimsel olarak korumak.

Etkilenen aşamalar:
R5, R6, R14

## D007 - Normal ve held-out deneylerin ayrılması

Tarih: 25.11.2026

Durum: KABUL

Konu:
İki deney protokolünün bilimsel olarak ayrılması.

Kanıt:
Proje kapsamı ve R5 sektör karar denetimi.

Karar:
Normal deney, altı sektör üzerinden grup tabanlı train/validation/test bölmelerine dayanacaktır.

Held-out deneyde Education örnekleri eğitim ve validation dışında tutulacaktır.

Held-out modelleri normal deneyde eğitilmiş model ağırlıklarından veya checkpointlerinden devam etmeyecektir.

Held-out deneyin hiperparametre seçimi, TF-IDF fit işlemi ve model seçimi yalnız izin verilen eğitim/validation verisine dayanacaktır.

Education verisinden etkilenmiş ayarlar held-out deneye kontrolsüz aktarılmayacaktır.

Normal ve held-out deney arasındaki skor farkı yalnızca sektör etkisine bağlanmayacaktır.

Kesin split oranları, hiperparametre arama protokolleri ve deney ayarları R6'da kilitlenmiştir (`docs/R6_PROTOCOL.md`).

Gerekçe:
Held-out sektörün görev özelindeki eğitim ve model seçimi süreçlerinden ayrı tutulması.

Etkilenen aşamalar:
R6, R7, R8, R9, R10, R14, R16
