"""
Yapay Sinir Ağı (YSA) ile El Yazısı Rakam Tanıma (MNIST)
Öğrenci: Ayşenur Daştan — Öğrenci No: 25019921041

Bu betik, MNIST veri seti üzerinde 0–9 arası el yazısı rakamları sınıflandırmak için
Keras Sequential API ile çok katmanlı bir Yapay Sinir Ağı (YSA) modeli oluşturur,
eğitir, test eder ve tüm görsel/metin çıktılarını kaydeder.
"""

import math
import os
import sys

# Windows terminalinde Türkçe karakterlerin sorunsuz yazdırılması için UTF-8 yapılandırması
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Matplotlib'in terminalde etkileşimli pencere açıp takılmaması için Agg arka ucu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential


def main() -> None:
    # Tekrarlanabilirlik (reproducibility) için rastgelelik tohumları
    np.random.seed(42)
    tf.random.set_seed(42)

    # Çıktı klasörünün oluşturulması
    images_dir = "images"
    os.makedirs(images_dir, exist_ok=True)

    # sonuclar.txt dosyasına yazılacak tüm satırları toplayan liste
    rapor_satirlari: list[str] = []

    def log(mesaj: str = "") -> None:
        """Mesajı hem ekrana yazdırır hem de sonuclar.txt tamponuna ekler."""
        print(mesaj)
        rapor_satirlari.append(mesaj)

    log("=" * 70)
    log("YAPAY SİNİR AĞI (YSA) İLE EL YAZISI RAKAM TANIMA (MNIST)")
    log("Öğrenci: Ayşenur Daştan | Öğrenci No: 25019921041")
    log("=" * 70)
    log()

    # =========================================================================
    # AŞAMA 1: VERİ SETİNİN YÜKLENMESİ, İNCELENMESİ VE NORMALİZASYON
    # =========================================================================
    log("--- AŞAMA 1: VERİ SETİ BOYUTLARI VE ÖN İŞLEME ---")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    log(f"Eğitim görüntüleri (x_train) boyutu : {x_train.shape}")
    log(f"Eğitim etiketleri  (y_train) boyutu : {y_train.shape}")
    log(f"Test görüntüleri   (x_test)  boyutu : {x_test.shape}")
    log(f"Test etiketleri    (y_test)  boyutu : {y_test.shape}")
    log(f"Normalizasyon öncesi piksel aralığı : [{x_train.min()}, {x_train.max()}]")

    # Eğitim setinden 5 örnek görüntüyü etiketleriyle birlikte çizip kaydetme
    fig, axes = plt.subplots(1, 5, figsize=(12, 3))
    for idx in range(5):
        axes[idx].imshow(x_train[idx], cmap="gray")
        axes[idx].set_title(f"Etiket: {y_train[idx]}", fontsize=12, fontweight="bold")
        axes[idx].axis("off")

    fig.suptitle("MNIST Eğitim Setinden 5 Örnek Görüntü", fontsize=14, fontweight="bold")
    plt.tight_layout()
    ornek_yol = os.path.join(images_dir, "ornek_veriler.png")
    plt.savefig(ornek_yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Örnek görüntüler kaydedildi         : {ornek_yol}")

    # Görüntüleri 0-1 aralığına normalize etme
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    log(f"Normalizasyon sonrası piksel aralığı: [{x_train.min():.1f}, {x_train.max():.1f}]")
    log()

    # =========================================================================
    # AŞAMA 2: YAPAY SİNİR AĞI MODELİNİN KURULMASI
    # =========================================================================
    log("--- AŞAMA 2: MODEL MİMARİSİ VE ÖZETİ ---")
    model = Sequential(
        [
            Flatten(input_shape=(28, 28)),
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(10, activation="softmax"),
        ],
        name="MNIST_YSA_Modeli",
    )

    # model.summary() çıktısını hem ekrana yazdırma hem de rapora ekleme
    summary_lines: list[str] = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    for line in summary_lines:
        log(line)
    log()

    # =========================================================================
    # AŞAMA 3: MODELİN DERLENMESİ VE EĞİTİLMESİ
    # =========================================================================
    epochs = 5
    batch_size = 64
    steps_per_epoch = math.ceil(len(x_train) / batch_size)
    total_iterations = steps_per_epoch * epochs

    log("--- AŞAMA 3: MODEL DERLEME VE EĞİTİM ---")
    log("Optimizer  : adam")
    log("Loss       : sparse_categorical_crossentropy")
    log("Metrics    : ['accuracy']")
    log(f"Epochs     : {epochs}")
    log(f"Batch Size : {batch_size}")
    log(f"1 Epoch İterasyon Sayısı : {steps_per_epoch} (ceil(60000 / 64))")
    log(f"Toplam İterasyon Sayısı  : {total_iterations} ({steps_per_epoch} x {epochs})")
    log()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    log()
    log("Eğitim Logları (Epoch Bazında):")
    acc_history = history.history["accuracy"]
    loss_history = history.history["loss"]
    for ep in range(epochs):
        log(
            f"  Epoch {ep + 1}/{epochs} "
            f"- loss: {loss_history[ep]:.4f} "
            f"- accuracy: {acc_history[ep]:.4f} (%{acc_history[ep] * 100:.2f})"
        )
    log()

    # =========================================================================
    # AŞAMA 4: DEĞERLENDİRME, GRAFİKLER VE TAHMİN SONUÇLARI
    # =========================================================================
    log("--- AŞAMA 4: TEST VERİ SETİ DEĞERLENDİRMESİ ---")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)

    log(f"Test Kaybı (Test Loss)        : {test_loss:.4f}")
    log(f"Test Doğruluğu (Test Accuracy): {test_accuracy:.4f} (%{test_accuracy * 100:.2f})")
    log()

    # 1) Eğitim doğruluğu ve kayıp grafiklerinin yan yana çizilmesi
    epoch_range = list(range(1, epochs + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Sol grafik: Eğitim Doğruluğu
    ax1.plot(epoch_range, acc_history, marker="o", linewidth=2.2, color="#1f77b4", label="Eğitim Doğruluğu")
    for x_val, y_val in zip(epoch_range, acc_history):
        ax1.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax1.set_title("Eğitim Doğruluğu (Accuracy)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Doğruluk (Accuracy)", fontsize=11)
    ax1.set_xticks(epoch_range)
    ax1.set_ylim(max(0.0, min(acc_history) - 0.03), min(1.01, max(acc_history) + 0.02))
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # Sağ grafik: Eğitim Kaybı
    ax2.plot(epoch_range, loss_history, marker="s", linewidth=2.2, color="#d62728", label="Eğitim Kaybı")
    for x_val, y_val in zip(epoch_range, loss_history):
        ax2.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax2.set_title("Eğitim Kaybı (Loss)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Kayıp (Loss)", fontsize=11)
    ax2.set_xticks(epoch_range)
    ax2.set_ylim(0.0, max(loss_history) * 1.18)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    fig.suptitle("MNIST YSA Modeli — Eğitim Doğruluğu ve Kayıp Grafikleri", fontsize=14, fontweight="bold")
    plt.tight_layout()
    egitim_grafik_yol = os.path.join(images_dir, "egitim_grafikleri.png")
    plt.savefig(egitim_grafik_yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Eğitim grafikleri kaydedildi  : {egitim_grafik_yol}")

    # 2) Test setinden 5 farklı görüntü seçip tahmin sonuçlarını görselleştirme
    secilen_indeksler = [0, 1, 2, 3, 4]
    secilen_goruntuler = x_test[secilen_indeksler]
    gercek_etiketler = y_test[secilen_indeksler]

    tahmin_olasiliklari = model.predict(secilen_goruntuler, verbose=0)
    tahmin_etiketleri = np.argmax(tahmin_olasiliklari, axis=1)

    log("Seçilen 5 Test Görüntüsü İçin Model Tahminleri:")
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.4))
    for i, test_idx in enumerate(secilen_indeksler):
        gercek = int(gercek_etiketler[i])
        tahmin = int(tahmin_etiketleri[i])
        guven = float(tahmin_olasiliklari[i][tahmin]) * 100.0
        renk = "green" if gercek == tahmin else "red"

        axes[i].imshow(secilen_goruntuler[i], cmap="gray")
        axes[i].set_title(
            f"Gerçek: {gercek} | Tahmin: {tahmin}\n(Güven: %{guven:.1f})",
            fontsize=11,
            fontweight="bold",
            color=renk,
        )
        axes[i].axis("off")

        durum = "DOĞRU" if gercek == tahmin else "YANLIŞ"
        log(f"  Test İndeks #{test_idx}: Gerçek={gercek}, Tahmin={tahmin}, Güven=%{guven:.2f} [{durum}]")

    fig.suptitle("Test Setinden 5 Örnek Görüntü ve Model Tahminleri", fontsize=14, fontweight="bold")
    plt.tight_layout()
    tahmin_yol = os.path.join(images_dir, "tahmin_sonuclari.png")
    plt.savefig(tahmin_yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"Tahmin sonuçları kaydedildi   : {tahmin_yol}")
    log()
    log("=" * 70)
    log("TÜM AŞAMALAR BAŞARIYLA TAMAMLANDI.")
    log("=" * 70)

    # Tüm sonuçları sonuclar.txt dosyasına UTF-8 olarak kaydetme
    sonuclar_yol = "sonuclar.txt"
    with open(sonuclar_yol, "w", encoding="utf-8") as f:
        f.write("\n".join(rapor_satirlari) + "\n")

    print(f"\nRapor dosyası kaydedildi: {sonuclar_yol}")


if __name__ == "__main__":
    main()
