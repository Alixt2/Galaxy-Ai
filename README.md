
# 🌌 Galaxy AI — Galaksi Sınıflandırma Sistemi

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flutter](https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Android](https://img.shields.io/badge/Android-3DDC84?style=for-the-badge&logo=android&logoColor=white)

![Accuracy](https://img.shields.io/badge/Accuracy-84.17%25-success)
![Macro F1](https://img.shields.io/badge/Macro_F1-69.88%25-blue)
![Classes](https://img.shields.io/badge/Classes-10-purple)
![Dataset](https://img.shields.io/badge/Images-21785-orange)

## 📖 Proje Hakkında

Galaxy AI, astronomik galaksi görüntülerini derin öğrenme
yöntemleri kullanarak morfolojik özelliklerine göre
10 farklı sınıfa ayıran bir yapay zekâ uygulamasıdır.

Proje kapsamında Galaxy10 SDSS veri seti kullanılarak
evrişimli sinir ağı (CNN) modelleri geliştirilmiş,
eğitilmiş ve karşılaştırılmıştır.

En başarılı model olan CNN V2, FastAPI aracılığıyla
Flutter tabanlı web ve Android uygulamasına entegre
edilmiştir.

Bu proje, Giresun Üniversitesi Bilgisayar Mühendisliği
Bölümü BİLM321 Makine Öğrenmesi dersi kapsamında
geliştirilmiştir.

## 🎯 Projenin Amaçları

- Galaksi görüntülerini otomatik olarak sınıflandırmak.
- Galaksilerin morfolojik özelliklerini analiz etmek.
- Derin öğrenme modellerinin performansını karşılaştırmak.
- Sınıf dengesizliğinin model üzerindeki etkisini incelemek.
- Eğitilmiş modeli kullanıcı dostu bir uygulamaya entegre etmek.
- Astronomik görüntü analizini daha erişilebilir hale getirmek.

## 📊 Veri Seti

| Özellik | Açıklama |
|---|---|
| Veri seti | Galaxy10 SDSS |
| Veri kaynağı | Sloan Digital Sky Survey / Galaxy Zoo |
| Toplam görüntü | 21.785 |
| Görüntü boyutu | 69 × 69 piksel |
| Renk kanalı | RGB (3 kanal) |
| Sınıf sayısı | 10 |
| Problem türü | Çok sınıflı görüntü sınıflandırma |
| Bağımsız test kümesi | 2.179 görüntü |

Veri seti bağlantısı:

https://astronn.readthedocs.io/en/latest/galaxy10.html

### Galaksi Sınıfları

| ID | Galaksi morfolojisi | Görüntü sayısı |
|---|---|---:|
| 0 | Önden görülen, sarmal kolsuz disk galaksi | 3.461 |
| 1 | Tamamen yuvarlak düzgün galaksi | 6.997 |
| 2 | Orta yuvarlaklıkta düzgün galaksi | 6.292 |
| 3 | Puro biçimli düzgün galaksi | 349 |
| 4 | Yuvarlak merkez şişkinlikli yandan disk galaksi | 1.534 |
| 5 | Kutu biçimli merkez şişkinlikli yandan disk galaksi | 17 |
| 6 | Merkez şişkinliği olmayan yandan disk galaksi | 589 |
| 7 | Sıkı kollu sarmal galaksi | 1.121 |
| 8 | Orta açıklıkta kollu sarmal galaksi | 906 |
| 9 | Gevşek kollu sarmal galaksi | 519 |
| | **Toplam** | **21.785** |

> Düzgün galaksi sınıfları eliptik galaksilerle,
> sarmal kolsuz disk sınıfı ise merceksi galaksilerle
> ilişkili olabilir. Ancak model doğrudan Hubble
> sınıflandırmasını değil, Galaxy10 SDSS morfolojik
> etiketlerini tahmin etmektedir.

## 🧠 Geliştirilen Modeller

### 1. DummyClassifier — Baseline Model

Derin öğrenme modellerinin başarısını değerlendirmek
amacıyla temel karşılaştırma modeli olarak kullanılmıştır.

### 2. CNN V1 — İlk Derin Öğrenme Modeli

Galaksi görüntülerinden görsel özellikler öğrenmek
amacıyla geliştirilen ilk evrişimli sinir ağı modelidir.

### 3. CNN V2 — Geliştirilmiş Model

CNN V1 modelinin performansını artırmak amacıyla
geliştirilmiştir.

- Evrişimli sinir ağı mimarisi
- Veri artırma
- Sınıf ağırlıklandırma
- GPU destekli eğitim
- Doğrulama performansına göre model seçimi
- 30 epoch eğitim
- Bağımsız test kümesi üzerinde değerlendirme

## 🏆 Model Performansı

### Model Karşılaştırması

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| DummyClassifier | %32,12 | %3,21 | %10,00 | %4,86 |
| CNN V1 | %72,33 | %53,40 | %53,22 | %52,41 |
| **CNN V2** | **%84,17** | **%70,34** | **%69,93** | **%69,88** |

CNN V2 modeli, CNN V1 modeline göre:

- Accuracy değerinde 11,84 yüzde puan artış
- Macro Precision değerinde 16,94 yüzde puan artış
- Macro Recall değerinde 16,71 yüzde puan artış
- Macro F1 değerinde 17,47 yüzde puan artış

sağlamıştır.

### Accuracy Karşılaştırması

```text
DummyClassifier  █████████████                   %32,12
CNN V1           █████████████████████████████   %72,33
CNN V2           ██████████████████████████████████ %84,17
```

### Macro F1 Karşılaştırması

```text
DummyClassifier  ██                              %4,86
CNN V1           █████████████████████           %52,41
CNN V2           ████████████████████████████    %69,88
```

Sınıf dengesizliği nedeniyle Accuracy metriğinin
yanında Macro Precision, Macro Recall ve Macro F1
metrikleri de kullanılmıştır.

## 📈 Model Değerlendirme

Model performansı aşağıdaki yöntemlerle değerlendirilmiştir:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix
- Classification Report
- Sınıf bazlı performans analizi
- Eğitim ve doğrulama performansı

CNN V2 modelinin en iyi doğrulama Macro F1 değeri
28. epoch sonunda %66,99 olarak elde edilmiştir.

## 📱 Mobil Uygulama

Galaxy AI mobil uygulaması Flutter kullanılarak
geliştirilmiştir.

### Uygulama Özellikleri

- Galeriden galaksi görüntüsü seçme
- Yapay zekâ ile görüntü analizi
- Galaksi sınıfının gösterilmesi
- Model güven skorunun gösterilmesi
- 10 sınıfa ait tahmin olasılıkları
- Model performans ekranı
- Modellerin grafiksel karşılaştırılması
- Karışıklık matrisi
- Sınıf bazlı performans sonuçları
- Koyu temalı kullanıcı arayüzü
- Android tablet desteği

Android APK oluşturulmuş ve gerçek bir Android
tablet üzerinde galaksi sınıflandırma işlemi
başarıyla test edilmiştir.

## ⚙️ Sistem Mimarisi

```mermaid
flowchart TD
    A[Flutter Web / Android] --> B[Galaksi Görüntüsü]
    B --> C[FastAPI REST API]
    C --> D[Görüntü Ön İşleme]
    D --> E[PyTorch CNN V2]
    E --> F[Sınıflandırma Sonucu]
    F --> G[Güven Skoru]
    F --> H[Sınıf Olasılıkları]
    G --> I[Flutter Arayüzü]
    H --> I
```

## 🔌 API Endpointleri

| Metot | Endpoint | Açıklama |
|---|---|---|
| GET | `/` | API durum bilgisi |
| POST | `/predict` | Galaksi görüntüsü sınıflandırma |
| GET | `/metrics` | Model performans sonuçları |
| GET | `/docs` | Swagger API dokümantasyonu |

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| Python | Model geliştirme |
| PyTorch | Derin öğrenme ve CNN eğitimi |
| NumPy | Sayısal veri işleme |
| Pandas | Veri analizi |
| Scikit-learn | Model değerlendirme |
| Matplotlib | Veri görselleştirme |
| Seaborn | Karışıklık matrisi ve grafikler |
| FastAPI | REST API geliştirme |
| Uvicorn | API sunucusu |
| Flutter | Mobil ve web uygulaması |
| Dart | Kullanıcı arayüzü |
| Android SDK | APK oluşturma |
| CUDA | GPU destekli model eğitimi |

## 🚀 Kurulum ve Çalıştırma

### 1. Projeyi Klonlama

```bash
git clone https://github.com/KULLANICI_ADIN/Galaxy-AI.git
cd Galaxy-AI
```

### 2. Python Sanal Ortamı

```bash
python -m venv astro_env
```

Windows:

```powershell
.\astro_env\Scripts\Activate.ps1
```

### 3. Python Kütüphaneleri

```bash
pip install -r requirements.txt
```

Eğitilmiş model ağırlıklarının ve gerekli veri
dosyalarının ayrıca temin edilmesi gerekmektedir.

### 4. FastAPI Sunucusunu Başlatma

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

API dokümantasyonu:

http://127.0.0.1:8000/docs

### 5. Flutter Web Uygulamasını Başlatma

```bash
cd galaxy_siniflandirici
flutter pub get
flutter run -d chrome --dart-define=API_BASE_URL=http://127.0.0.1:8000
```

### 6. Android APK Oluşturma

```bash
flutter build apk --release --dart-define=API_BASE_URL=http://BILGISAYAR_IP:8000
```

Oluşturulan APK dosyası:

```text
build/app/outputs/flutter-apk/app-release.apk
```

Android cihazın ve API sunucusunun birbirine
erişebildiği bir ağ bağlantısı bulunmalıdır.

## 🖼️ Uygulama Ekran Görüntüleri

<!--
Ekran görüntülerini screenshots klasörüne ekledikten
sonra aşağıdaki satırların yorum işaretlerini kaldır.

[Ana Ekran](screenshots/WhatsApp Image 2026-12-28 at 16.10.50 (1).jpeg)
![Analiz Sonucu](screenshots/prediction.png)
![Model Performansı](screenshots/performance.png)
![Karışıklık Matrisi](screenshots/confusion_matrix.png)
-->

## 📋 Model Kartı

| Özellik | Açıklama |
|---|---|
| Model adı | Galaxy AI CNN V2 |
| Model türü | Convolutional Neural Network |
| Framework | PyTorch |
| Eğitim veri seti | Galaxy10 SDSS |
| Girdi | RGB galaksi görüntüsü |
| Çıktı | 10 sınıfa ait tahmin olasılıkları |
| Test Accuracy | %84,17 |
| Macro F1 | %69,88 |
| Kullanım alanı | Astronomik görüntü sınıflandırma |
| Dağıtım | FastAPI ve Flutter |
| Kullanım amacı | Akademik ve eğitim amaçlı |

## ⚠️ Modelin Sınırlılıkları

- Veri setinde sınıf dengesizliği bulunmaktadır.
- 5 numaralı sınıfta yalnızca 17 görüntü vardır.
- Model, 5 numaralı sınıfın bağımsız test örneklerini
  doğru sınıflandıramamıştır.
- Farklı teleskoplardan elde edilen görüntülerde
  model performansı değişebilir.
- Düzensiz galaksiler ayrı bir sınıf olarak bulunmamaktadır.
- Model güven skoru kesin doğruluk garantisi değildir.
- Mevcut Android uygulaması FastAPI sunucusuna bağımlıdır.
- Model bilimsel uzman değerlendirmesinin yerine geçmez.

## 🔮 Gelecek Çalışmalar

- [x] Veri seti analizi
- [x] DummyClassifier geliştirme
- [x] CNN V1 eğitimi
- [x] CNN V2 geliştirme
- [x] Model performans karşılaştırması
- [x] FastAPI entegrasyonu
- [x] Flutter web uygulaması
- [x] Android APK oluşturma
- [x] Android tablet testi
- [ ] ONNX model dönüşümü
- [ ] Cihaz üzerinde model çalıştırma
- [ ] Tamamen çevrimdışı mobil uygulama
- [ ] Grad-CAM ile açıklanabilir yapay zekâ
- [ ] Sistematik hiperparametre optimizasyonu
- [ ] Çapraz doğrulama
- [ ] ROC ve Precision-Recall eğrileri
- [ ] Daha geniş astronomik veri setleriyle eğitim

## 📚 Kaynaklar

- Galaxy10 SDSS:
  https://astronn.readthedocs.io/en/latest/galaxy10.html

- Sloan Digital Sky Survey:
  https://www.sdss.org/

- Galaxy Zoo:
  https://www.zooniverse.org/projects/zookeeper/galaxy-zoo

- PyTorch:
  https://pytorch.org/

- Scikit-learn:
  https://scikit-learn.org/

- FastAPI:
  https://fastapi.tiangolo.com/

- Flutter:
  https://flutter.dev/

## 🎓 Akademik Bilgiler

- **Üniversite:** Giresun Üniversitesi
- **Fakülte:** Mühendislik Fakültesi
- **Bölüm:** Bilgisayar Mühendisliği
- **Ders:** BİLM321 Makine Öğrenmesi
- **Ders Sorumlusu:** Doç. Dr. Muhammet ÇAKMAK
- **Dönem:** 2026–2027 Güz Yarıyılı
- **Geliştirici:** Ali ALTUNOK

---

<p align="center">
  <b>🌌 Galaxy AI</b><br>
  Yapay zekâ ile evreni keşfet.
</p>
