# downtime-risk-tabular

Fabrika makinelerinde **önümüzdeki 24 saat içinde arıza riskini** tahmin eden kestirimci bakım projesi.
Odak: zaman pencereli özellik mühendisliği, sızıntı (leakage) testi, aşırı dengesiz sınıf (~%2 pozitif).

> **Durum: devam ediyor.** Aşağıdaki "Bulgular" bölümü ara sonuçlardır.

## Veri

Microsoft Azure Predictive Maintenance veri seti (Kaggle, `arnabbiswas1/microsoft-azure-predictive-maintenance`):
100 makine, 2015 yılı saatlik telemetri (voltaj, devir, basınç, titreşim), hata, bakım ve arıza kayıtları.
**Veri sentetiktir**, gerçek fabrika verisi değildir.

Veriyi indirip CSV dosyalarını `data/raw/` klasörüne koyun (git'e dahil değildir).

## Yöntem

- Hedef: `y = 1` eğer makine t anından sonraki 24 saat içinde arızalanırsa (aynı saatteki çoklu bileşen arızaları tek olay sayıldı).
- Özellikler: 3 ve 24 saatlik kayan ortalama/std (yalnızca geçmiş), son 24 saatteki hata sayıları, bileşen başına son bakımdan bu yana geçen gün (`merge_asof` ile yalnızca geçmiş kayıtlar).
- Doğrulama: rastgele değil, **zamana göre** ayırma (eğitim Ocak-Ağustos, doğrulama Eylül-Ekim, test Kasım-Aralık kilitli) ve aralarında hedef pencereyi kapsayan boşluk.
- Model: scikit-learn `HistGradientBoostingClassifier`. Metrik: PR-AUC (rastgele referans = pozitif oran).

## Bulgular (ara)

İlk modelin doğrulama PR-AUC değeri 0,9996 çıktı. Bu gerçekçi olmadığı için şüphelenip teşhis yaptım:

- Hata kayıtları arızadan önceki 19-24 saatlik pencerede yığılıyor (hataların %27,3'ü 24 saat içinde arızayla bitiyor), ama hata özelliklerini çıkarmak sonucu neredeyse değiştirmedi (24 saat uyarı süreli hedefte 0,806 → 0,803).
- Uyarı süresi uzadıkça PR-AUC kademeli düşüyor (0 sa: 0,94; 24 sa: 0,81; 72 sa: 0,36; 168 sa: 0,34). Sinyal güçlü ve uzun vadeli, bu da sentetik verinin doğasından kaynaklanıyor olabilir.
- Telemetri (0,19) ve bileşen yaşı (0,29) tek başına zayıf, birlikte güçlü (0,77).

Bu sonuçlar sızıntı olmadığını **kanıtlamaz**; sadece bariz kaynakları eledim.

- Makineye göre ayırma testi (70 makine eğitim, 30 yeni makine; 24 saat uyarı süreli hedef): yeni makinelerde PR-AUC 0,82, tanıdık makinelerde 0,78, yani model makine kimliğini ezberlemiyor. `age`/`model` sütunları çıkarılınca sonuç yaklaşık 0,02-0,03 düşüyor. Yüksek skorun en olası açıklaması, sentetik verinin arıza öncesi bozulmayı tutarlı kurallarla üretmiş olması; bu henüz kanıtlanmış değil.

## Eşik seçimi ve kalibrasyon

Hedef: 24 saat uyarı süreli pencere (t+24 ... t+48 saat). Aşağıdaki sonuçlar doğrulama döneminindir (Eylül-Ekim); test dönemi (Kasım-Aralık) henüz kullanılmadı.

**Maliyet varsayımı (benim varsayımım, gerçek bir fabrikadan alınmadı):** kaçırılan arıza = 10, yanlış alarm = 1.

| Durum | Maliyet |
|---|---|
| Hiç alarm vermemek (Eylül-Ekim) | 25.560 |
| En iyi eşik 0,07 (Eylül-Ekim) | 3.868 (precision 0,54, recall 0,93) |

![Maliyet eğrisi](reports/cost_curve.png)
![Precision-Recall](reports/pr_curve.png)

## Olay bazlı değerlendirme (doğrulama: Eylül-Ekim)

Saatlik precision/recall yerine bakım ekibinin sorusu ölçüldü: *her arızadan önce (25-48 saat önce) en az bir alarm geldi mi, kaç ayrı yanlış alarm oldu?* Ardışık alarm saatleri (aralarında ≤24 saat) tek alarm olayı sayıldı. Maliyet varsayımı (gerçek fabrikadan alınmadı): kaçırılan arıza = 50, yanlış alarm olayı = 1.

| Eşik | Yakalanan arıza | Yanlış alarm olayı | Yanlış alarm / 100 makine-gün |
|---|---|---|---|
| 0,07 | 103/103 | 243 | 4,12 |
| **0,50** | **102/103** | **71** | **1,20** |
| 0,80 | 94/103 | 35 | 0,59 |
| 0,95 | 69/103 | 11 | 0,19 |

Hiç alarm vermemenin maliyeti 5.150, eşik 0,50'de 121. **Seçilen eşik: 0,50** (test dönemine bakmadan donduruldu). Not: 0,20-0,50 arasındaki maliyet farkı tek bir kaçırılan arızaya bağlı, yani bu aralık pratikte eşit; 103 olaylık küçük bir örnek. Önceki saatlik hesaptan gelen 0,07 eşiği olay bazında gereksiz çok yanlış alarm veriyordu ve terk edildi.

## Olay bazlı değerlendirme (doğrulama: Eylül-Ekim)

Saatlik precision/recall yerine bakım ekibinin sorusu ölçüldü: *her arızadan önce (25-48 saat önce) en az bir alarm geldi mi, kaç ayrı yanlış alarm oldu?* Ardışık alarm saatleri (aralarında ≤24 saat) tek alarm olayı sayıldı. Maliyet varsayımı (gerçek fabrikadan alınmadı): kaçırılan arıza = 50, yanlış alarm olayı = 1.

| Eşik | Yakalanan arıza | Yanlış alarm olayı | Yanlış alarm / 100 makine-gün |
|---|---|---|---|
| 0,07 | 103/103 | 243 | 4,12 |
| **0,50** | **102/103** | **71** | **1,20** |
| 0,80 | 94/103 | 35 | 0,59 |
| 0,95 | 69/103 | 11 | 0,19 |

Hiç alarm vermemenin maliyeti 5.150, eşik 0,50'de 121. **Seçilen eşik: 0,50** (test dönemine bakmadan donduruldu). Not: 0,20-0,50 arasındaki maliyet farkı tek bir kaçırılan arızaya bağlı, yani bu aralık pratikte eşit; 103 olaylık küçük bir örnek. Önceki saatlik hesaptan gelen 0,07 eşiği olay bazında gereksiz çok yanlış alarm veriyordu ve terk edildi.

Bu sonuç sentetik verinin ne kadar öğrenilebilir olduğunu gösterir; gerçek fabrika performansı olarak yorumlanmamalıdır.

**Kalibrasyon:** Model olasılıkları sıralama için iyi ama tam kalibre değil. Orta bölgede gerçek risk tahminden yüksek, üst bölgede tahmin fazla iddialı (ör. tahmin 0,96 iken gerçek 0,89).

![Kalibrasyon](reports/calibration.png)

Eylül verisiyle Platt ve isotonic kalibratör öğrenip Ekim'de ölçtüm: Brier skoru ham modelde 0,00733, Platt'ta 0,00733, isotonic'te 0,00740; maliyet de anlamlı değişmedi. Kalibratör uygulanmadı. Olası neden: kalibratör verisinde yalnızca yaklaşık 50 bağımsız arıza olayı var (bir arıza ~24 pozitif satır üretiyor); bu bir tahmindir, doğrulanmadı.

**Sınırlama:** Precision/recall saatlik satırlar üzerinden hesaplandı. Bir arıza birden fazla pozitif satır ürettiği için bu, "arızaların %93'ü yakalandı" anlamına gelmez. Olay bazlı değerlendirme henüz yapılmadı.

## Kilitli test sonucu (Kasım-Aralık)

Eşik (0,50) ve model ayarları doğrulama döneminde seçilip donduruldu (git geçmişinde test sonucundan önceki commit); model yalnızca Ocak-Ağustos verisiyle eğitildi. Test dönemine tek seferde bakıldı, sonuç sonrası hiçbir şey değiştirilmedi.

| | Doğrulama | Test |
|---|---|---|
| Satır bazlı PR-AUC (rastgele ≈ 0,018) | 0,806 | 0,847 |
| Yakalanan arıza | 102/103 (%99,0) | 102/104 (%98,1) |
| Yanlış alarm olayı | 71 | 67 |
| Yanlış alarm / 100 makine-gün | 1,20 | 1,15 |

Test maliyeti (50:1 varsayımıyla) 167; hiç alarm vermemenin maliyeti 5.200. Doğrulamadaki 121'e göre fark, 1 yerine 2 arızanın kaçırılmasından geliyor; ~100 olaylık örnekte bu fark anlamlı değil.

## Kilitli test sonucu (Kasım-Aralık)

Eşik (0,50) ve model ayarları doğrulama döneminde seçilip donduruldu (git geçmişinde test sonucundan önceki commit); model yalnızca Ocak-Ağustos verisiyle eğitildi. Test dönemine tek seferde bakıldı, sonuç sonrası hiçbir şey değiştirilmedi.

| | Doğrulama | Test |
|---|---|---|
| Satır bazlı PR-AUC (rastgele ≈ 0,018) | 0,806 | 0,847 |
| Yakalanan arıza | 102/103 (%99,0) | 102/104 (%98,1) |
| Yanlış alarm olayı | 71 | 67 |
| Yanlış alarm / 100 makine-gün | 1,20 | 1,15 |

Test maliyeti (50:1 varsayımıyla) 167; hiç alarm vermemenin maliyeti 5.200. Doğrulamadaki 121'e göre fark, 1 yerine 2 arızanın kaçırılmasından geliyor; ~100 olaylık örnekte bu fark anlamlı değil.

**Yorum ve sınırlar:** Sonuç, modelin ve eşiğin zaman içinde tutarlı olduğunu gösterir. Veri sentetiktir ve arıza öncesi bozulma simülatör tarafından tutarlı kurallarla üretilmiş olabilir; bu nedenle %98-99 yakalama oranı gerçek bir fabrikadaki performansı temsil etmez. Veri setinde yapay bir izin (artefakt) bulunmadığı kanıtlanmış değildir.

## Yapılacaklar

- [x] Makineye göre ayırma testi (model makineleri ezberliyor mu?)
- [x] Eşik seçimi (yanlış alarm maliyeti vs kaçırılan arıza)
- [x] Kalibrasyon eğrisi
- [x] SHAP ile özellik katkısı
  [x] Olay bazlı değerlendirme
- [x] Test döneminde nihai değerlendirme

## Çalıştırma

    python src/make_target.py
    python src/build_features.py
    python src/add_history_features.py
    python src/threshold_calibration.py
    python src/calibrate.py
    python src/event_eval.py
    python src/shap_analysis.py
    python src/final_test.py

    ## Özellik katkısı (SHAP)

Permütasyon tabanlı SHAP (400 satırlık dengeli örnek: 200 pozitif, 200 negatif; 24 saat uyarı süreli hedef). Ortalama |SHAP| sıralaması:

1. `days_since_comp1..4` (son bileşen değişiminden bu yana geçen gün): ilk dört sıra
2. `rotate_mean_3h`, `volt_mean_24h`, `vibration_mean_3h`: kısa vadeli sensör özetleri
3. `age`: ikincil

Hata sayısı özellikleri ilk 12'de yer almıyor.

![SHAP bar](reports/shap_bar.png)
![SHAP beeswarm](reports/shap_beeswarm.png)

**Sınırlama:** SHAP modelin neye baktığını gösterir, arızanın gerçek nedenini değil; veri sentetiktir. Hesap yaklaşıktır (permütasyon açıklayıcı, küçük arka plan), yakın sıralamalar kesin değildir.

**Yön (beeswarm grafiğinden):** Bileşen son değişiminden bu yana geçen gün arttıkça risk artıyor (`days_since_comp1..4`). Genel olarak yüksek voltaj, titreşim ve basınç ile **düşük** devir (`rotate_mean_*`) riski artırıyor; yaşlı makineler ve `model4` dışındaki modeller daha riskli. Titreşimde bazı örnekler ters yönde, yani etki her durumda tek yönlü değil.