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

## Yapılacaklar

- [x] Makineye göre ayırma testi (model makineleri ezberliyor mu?)
- [ ] Eşik seçimi (yanlış alarm maliyeti vs kaçırılan arıza)
- [ ] Kalibrasyon eğrisi
- [ ] SHAP ile özellik katkısı
- [ ] Test döneminde nihai değerlendirme

## Çalıştırma

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/make_target.py
    python src/build_features.py
    python src/add_history_features.py
    python src/train_lead.py