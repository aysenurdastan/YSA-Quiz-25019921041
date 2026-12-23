# Yapay Sinir Ağı (YSA) ile El Yazısı Rakam Tanıma (MNIST)

## Öğrenci Bilgileri

- **Ad Soyad:** Ayşenur Daştan
- **Öğrenci No:** 25019921041

---

## Projenin Adı ve Amacı

**Proje Adı:** Yapay Sinir Ağı (YSA) ile El Yazısı Rakam Tanıma (MNIST)

**Amaç:** Bu projenin amacı, 0 ile 9 arasındaki el yazısı rakam görüntülerini yüksek doğrulukla sınıflandırabilen çok katmanlı bir Yapay Sinir Ağı (YSA / Multi-Layer Perceptron) modeli geliştirmek, modeli MNIST veri seti üzerinde eğitip test etmek ve elde edilen eğitim/test sonuçlarını grafikler ve metin raporu halinde sunmaktır.

---

## Kullanılan Veri Seti

Projede derin öğrenme alanında standart kıyaslama (benchmark) veri setlerinden biri olan **MNIST** (*Modified National Institute of Standards and Technology*) veri seti kullanılmıştır:

- **Eğitim Seti (`x_train`, `y_train`):** 60.000 adet görüntü `(60000, 28, 28)` ve etiket `(60000,)`
- **Test Seti (`x_test`, `y_test`):** 10.000 adet görüntü `(10000, 28, 28)` ve etiket `(10000,)`
- **Görüntü Formatı:** 28 × 28 piksel, gri tonlamalı (grayscale)
- **Sınıf Sayısı:** 10 sınıf (`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`)
- **Ön İşleme:** Ham piksel değerleri `[0, 255]` aralığından `/ 255.0` işlemi ile `[0.0, 1.0]` aralığına normalize edilmiştir.

### Eğitim Setinden Örnek Görüntüler

![MNIST Eğitim Setinden 5 Örnek Görüntü](images/ornek_veriler.png)

---

## Kullanılan Teknolojiler ve Kütüphaneler

- **Python** (3.11.9)
- **TensorFlow / Keras** (`tensorflow` 2.21.0) — Veri yükleme, `Sequential` model mimarisi, eğitim ve değerlendirme
- **NumPy** (`numpy` 2.2.1) — Sayısal dizi işlemleri ve tahmin sınıflarının (`argmax`) belirlenmesi
- **Matplotlib** (`matplotlib` 3.10.0, `Agg` arka ucu) — Örnek görüntüler, eğitim grafikleri ve tahmin sonuçlarının görselleştirilmesi

---

## Proje Klasör Yapısı ve Çalıştırma

```text
.
├── mnist_ysa.py                 # Çalıştırılabilir ana Python betiği
├── sonuclar.txt                 # Veri boyutları, model özeti, eğitim logları ve test sonuçları
├── README.md                    # Proje dokümantasyonu ve sonuçların yorumlanması
└── images/
    ├── ornek_veriler.png        # Eğitim setinden 5 örnek görüntü ve etiketleri
    ├── egitim_grafikleri.png    # Eğitim doğruluğu (accuracy) ve kayıp (loss) grafikleri
    └── tahmin_sonuclari.png     # Test setinden 5 örnek görüntü için gerçek/tahmin karşılaştırması
```

```bash
pip install tensorflow numpy matplotlib
python mnist_ysa.py
```

---

## Model Mimarisi ve Eğitim Parametreleri

Model, Keras `Sequential` API ile bir giriş (düzleştirme) katmanı, iki gizli katman ve bir çıkış katmanından oluşacak şekilde kurulmuştur:

| Katman | Tür | Çıkış Boyutu | Nöron Sayısı | Aktivasyon | Parametre Sayısı |
| :--- | :--- | :--- | :---: | :---: | ---: |
| Giriş Katmanı | `Flatten` (`input_shape=(28, 28)`) | `(None, 784)` | 784 (28×28 piksel) | — | 0 |
| 1. Gizli Katman | `Dense` | `(None, 128)` | 128 | `relu` | 100.480 |
| 2. Gizli Katman | `Dense` | `(None, 64)` | 64 | `relu` | 8.256 |
| Çıkış Katmanı | `Dense` | `(None, 10)` | 10 | `softmax` | 650 |

- **Toplam Parametre Sayısı:** `109.386` (tamamı eğitilebilir)

### Eğitim Parametreleri

| Parametre | Değer |
| :--- | :--- |
| **Optimizer** | `adam` |
| **Kayıp Fonksiyonu (Loss)** | `sparse_categorical_crossentropy` |
| **Metrik (Metrics)** | `['accuracy']` |
| **Epoch Sayısı** | `5` |
| **Batch Size** | `64` |

---

## Modelin Gerçek Başarı Oranı ve Eğitim Sonuçları

Model 5 epoch boyunca eğitildikten sonra 10.000 görüntülük test veri seti üzerinde değerlendirilmiş ve aşağıdaki gerçek sonuçlar elde edilmiştir:

- **Test Doğruluğu (Test Accuracy):** `%97.60` (`0.9760`)
- **Test Kaybı (Test Loss):** `0.0772`

### Epoch Bazında Eğitim Logları

| Epoch | Eğitim Kaybı (Loss) | Eğitim Doğruluğu (Accuracy) |
| :---: | :---: | :---: |
| 1 / 5 | `0.2813` | `0.9195` (%91.95) |
| 2 / 5 | `0.1165` | `0.9658` (%96.58) |
| 3 / 5 | `0.0800` | `0.9760` (%97.60) |
| 4 / 5 | `0.0597` | `0.9820` (%98.20) |
| 5 / 5 | `0.0445` | `0.9871` (%98.71) |

### Eğitim Doğruluğu ve Kayıp Grafikleri

![Eğitim Doğruluğu ve Kayıp Grafikleri](images/egitim_grafikleri.png)

### Test Setinden Örnek Tahmin Sonuçları

Test setinden seçilen 5 farklı rakam (`7, 2, 1, 0, 4`) üzerinde model tüm örnekleri doğru tahmin etmiştir:

![Test Setinden 5 Örnek Görüntü ve Model Tahminleri](images/tahmin_sonuclari.png)

Detaylı model özeti, veri boyutları ve tüm çıktı kayıtları [`sonuclar.txt`](sonuclar.txt) dosyasında yer almaktadır.

---

## Sonuçların Yorumlanması

### 1. Görüntüleri neden normalize ettiniz?

Ham MNIST görüntülerindeki piksel yoğunlukları `0` ile `255` arasında değişmektedir. Bu değerleri `255.0`'a bölerek `[0, 1]` aralığına indirgemek şu temel avantajları sağlar:

- **Daha hızlı ve kararlı öğrenme:** Büyük girdi değerleri ağırlık çarpımlarını ve gradyanları aşırı büyüterek optimizasyon sürecini zorlaştırabilir. Ölçeklenmiş küçük değerlerle `Adam` gibi gradyan tabanlı algoritmalar çok daha hızlı ve dengeli yakınsar.
- **Sayısal kararlılık:** Özellikle `softmax` gibi üstel işlem içeren aktivasyonlarda taşma (overflow) veya kararsız gradyan oluşumunun önüne geçilir.
- **Eşit özellik ölçeği:** Tüm giriş pikselleri aynı sayısal aralıkta temsil edildiği için ağırlıklar dengeli şekilde güncellenir.

### 2. Çıkış katmanında neden 10 nöron kullandınız?

El yazısı rakam tanıma problemi, görüntülerin **0'dan 9'a kadar 10 farklı sınıftan** birine atanması gereken çok sınıflı (multi-class) bir sınıflandırma problemidir. Çıkış katmanındaki her bir nöron bir rakam sınıfını (0, 1, 2, ..., 9) temsil eder ve görüntünün o sınıfa ait olma olasılığını üretir. Bu nedenle çıkış katmanında sınıf sayısı kadar, yani **10 nöron** kullanılmıştır.

### 3. Softmax aktivasyon fonksiyonunun görevi nedir?

`Softmax` aktivasyon fonksiyonu, çıkış katmanındaki 10 nörondan elde edilen ham skorları (logitleri) **0 ile 1 arasında olasılık değerlerine** dönüştürür ve 10 sınıfın olasılıkları toplamının **1** olmasını sağlar:

$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=0}^{9} e^{z_j}}$$

Bu sayede model çıktısı yorumlanabilir bir olasılık dağılımı haline gelir, `sparse_categorical_crossentropy` kayıp fonksiyonu ile uyumlu çalışır ve en yüksek olasılığa sahip sınıf (`argmax`) modelin tahmini olarak seçilir.

### 4. 60.000 eğitim örneği, 64 batch size ve 5 epoch için bir epoch içerisindeki ve toplam iterasyon sayısı nedir?

Bir **iterasyon (step)**, modelin 1 batch (64 örnek) üzerinden ileri besleme yapıp ağırlıklarını bir kez güncellemesidir:

- **1 Epoch içerisindeki iterasyon sayısı:**
  $$\frac{60.000}{64} = 937{,}5$$
  60.000 sayısı 64'e tam bölünmediği için ilk 937 batch 64'er örnek (`937 × 64 = 59.968`), son kalan eksik batch ise `32` örnek içerir. Son eksik batch de bir iterasyon sayıldığından yukarı yuvarlama ($\lceil 937{,}5 \rceil$) yapılır ve **1 epoch'ta 938 iterasyon** gerçekleşir.
- **5 Epoch için toplam iterasyon sayısı:**
  $$938 \times 5 = 4.690 \text{ iterasyon}$$

Bu değer, eğitim sırasında Keras'ın ekrana yazdırdığı `938/938` adım sayısıyla birebir uyumludur.

### 5. Modelinizin başarı oranı nedir? Performansı artırmak için neler yapılabilir?

Modelimiz yalnızca 5 epoch sonunda test veri setinde **%97.60 doğruluk (`0.9760`)** ve **0.0772 test kaybı** elde etmiştir. Eğitim doğruluğu (`%98.71`) ile test doğruluğu (`%97.60`) birbirine yakın olduğundan model iyi genelleme yapmaktadır.

Performansı daha da artırmak için şu yöntemler uygulanabilir:

- **Evrişimli Sinir Ağı (CNN) kullanımı:** `Flatten` katmanı görüntünün iki boyutlu uzamsal ilişkilerini kaybeder. `Conv2D` ve `MaxPooling2D` katmanlarından oluşan bir CNN mimarisi, kenar ve şekil örüntülerini doğrudan öğrenerek MNIST doğruluğunu `%99` ve üzerine taşıyabilir.
- **Daha fazla epoch ve öğrenme oranı planlaması:** Eğitim epoch sayısı artırılıp (ör. 10–20 epoch) `EarlyStopping` ve `ReduceLROnPlateau` gibi geri çağırımlar (callbacks) eklenebilir.
- **Dropout kullanımı:** Gizli katmanlar arasına `Dropout` (ör. `0.2–0.3`) eklenmesi, daha uzun eğitimlerde oluşabilecek aşırı öğrenmeyi (overfitting) önler.
- **Batch Normalization:** Gizli katmanlardan sonra `BatchNormalization` kullanmak eğitimi hızlandırır ve genelleme performansını iyileştirir.
- **Veri Artırma (Data Augmentation):** Eğitim görüntülerine küçük açılı döndürme, kaydırma veya ölçekleme uygulanarak modelin farklı el yazısı stillerine karşı dayanıklılığı artırılabilir.
- **Doğrulama Seti (Validation Split) ile hiperparametre ayarı:** Eğitim sırasında `validation_split` kullanarak katman genişliği, batch size ve öğrenme oranı sistematik olarak optimize edilebilir.

