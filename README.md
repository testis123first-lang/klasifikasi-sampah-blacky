# Klasifikasi Jenis Sampah Menggunakan CNN Berbasis MobileNetV2

Implementasi TensorFlow/Keras untuk project akhir **IS794 Deep Learning** (Kelompok Blacky, IS794-D, Universitas Multimedia Nusantara): klasifikasi foto sampah ke dalam **15 kelas** dengan **MobileNetV2 + transfer learning**, dibandingkan dengan **ResNet50**, lengkap dengan aplikasi web Streamlit.

---

## 📋 Overview

Pemilahan sampah secara manual memakan waktu dan tenaga, padahal pemilahan di sumber penting untuk daur ulang. Project ini membangun model *Convolutional Neural Network* (CNN) yang mengenali jenis sampah dari satu foto.

- **Tujuan:** membangun model klasifikasi 15 kelas sampah dengan MobileNetV2 dan transfer learning, membandingkannya dengan ResNet50 pada konfigurasi yang sama, lalu mengevaluasi accuracy, precision, recall, F1-score, dan loss.
- **Dataset:** data primer hasil *web scraping* dan foto yang diambil sendiri oleh anggota kelompok, 15 kelas, 1.103 gambar setelah audit kualitas.
- **Metode:** transfer learning dua tahap (latih *classifier head*, lalu *fine-tuning* 30 layer terakhir dengan BatchNorm dibekukan), data augmentation, dan audit dataset untuk mencegah kebocoran data antar-split.
- **Hasil:** MobileNetV2 mencapai **accuracy 72,35%** dan **weighted F1-score 0,7178** pada 170 gambar test, sedikit di atas ResNet50 (68,82%) dengan ukuran model sekitar 10 kali lebih kecil.

### Key Features

- **15 kelas sampah:** aluminum, battery, cardboard, cigarette, e_waste, food_waste, glass, metal, organic, paper, plastic, rubber, styrofoam, textile, wood.
- **Model ringan:** MobileNetV2 dengan 2,28 juta parameter (±9,7 MB), cocok untuk aplikasi web maupun perangkat kecil (versi TFLite ±2,6 MB).
- **Audit kebocoran data:** pemeriksaan MD5 dan *perceptual hash* menemukan 18 pasang gambar kembar atau hampir kembar antar-split, yang kemudian dikeluarkan dari data validation/test.
- **Perbandingan arsitektur yang adil:** MobileNetV2 dan ResNet50 dilatih dengan data, augmentasi, *classifier head*, dan hyperparameter yang sama.
- **Aplikasi web:** unggah atau potret sampah, lalu aplikasi menampilkan 3 kelas teratas beserta confidence. Kalau confidence di bawah 60%, pengguna diminta memotret ulang.

---

## 🎯 Key Contributions

- **Dataset primer 15 kelas:** jumlah kelas lebih banyak dari penelitian terdahulu yang kami rangkum (maksimal 13 kelas), termasuk pasangan kelas yang mirip secara visual seperti paper–cardboard dan organic–food_waste.
- **Evaluasi yang lebih jujur:** audit duplikat antar-split menunjukkan bahwa accuracy eksperimen awal (±74%) terlalu optimis. Hasil final dihitung pada data test yang sudah bersih.
- **Analisis kesalahan per kelas dan per kelompok:** di level kelompok Organik / Anorganik / B3, 88,2% prediksi MobileNetV2 sudah benar, dan 27 dari 47 kesalahan masih berada di dalam kelompok yang sama.
- **Diagnosis fine-tuning:** penyebab fine-tuning belum menaikkan hasil dijelaskan dan dibuktikan dari log training (jumlah data kecil, BatchNorm yang ikut dilatih pada eksperimen awal, dan cara memilih bobot terbaik).
- **Model siap pakai:** model di-export ulang tanpa layer Lambda (format `.keras` dan `.tflite`) dan sudah diverifikasi memberi prediksi identik dengan model hasil training.

---

## Project Architecture / Research Workflow

<p align="center">
  <img src="assets/research_framework.png" alt="Alur penelitian klasifikasi jenis sampah" width="900">
</p>

| Tahap | Input | Proses | Output | Tools |
|---|---|---|---|---|
| 1. Pengumpulan data | Web dan kamera HP | Scraping dan foto sendiri | 1.132 gambar mentah | Python, browser |
| 2. Cleaning | Gambar mentah | Konversi RGB, resize 224×224, JPG | Folder `clean/` | Pillow |
| 3. Split | Folder `clean/` | Train / validation / test ±70:15:15 | Folder `split/` | Python |
| 4. EDA dan audit | Folder `split/` | Sebaran kelas, MD5, pHash, cek visual | 1.103 gambar final | imagehash, Matplotlib |
| 5. Training | Data train dan validation | Augmentasi, transfer learning, fine-tuning | Model `.keras` | TensorFlow/Keras |
| 6. Evaluasi | Data test | Accuracy, precision, recall, F1, confusion matrix | Laporan metrik | scikit-learn, seaborn |
| 7. Deployment | Model final | Export tanpa Lambda, aplikasi web | `deploy/`, `app.py` | Keras, Streamlit |

---

## 🚀 Installation

### Requirements

- Python 3.10+ (aplikasi diuji dengan Python 3.13)
- TensorFlow 2.16+ dengan Keras 3 (aplikasi: TensorFlow 2.22.0, Keras 3.15.1)
- GPU tidak wajib: seluruh training project ini dijalankan dengan CPU

### Setup

1. Clone repository:
```bash
git clone https://github.com/testis123first-lang/klasifikasi-sampah-blacky.git
cd klasifikasi-sampah-blacky
```

2. Buat virtual environment:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate
```

3. Install dependencies:
```bash
# untuk menjalankan aplikasi web saja
pip install -r requirements.txt

# untuk menjalankan ulang notebook training
pip install -r requirements-training.txt
```

4. Jalankan aplikasi:
```bash
streamlit run app.py
```
Browser akan terbuka di `http://localhost:8501`. Folder `deploy/` sudah berisi model, jadi tidak perlu training ulang.

---

## 📊 Dataset Preparation

### waste_dataset (data primer Kelompok Blacky)

| Item | Keterangan |
|---|---|
| Sumber | Web scraping dan foto yang diambil sendiri oleh anggota kelompok |
| Jumlah kelas | 15 |
| Jumlah gambar awal | 1.132 |
| Jumlah gambar final | 1.103 (setelah 29 gambar dikeluarkan saat audit) |
| Format | JPG, RGB, 224×224 piksel (folder `clean/` dan `split/`) |
| Pembagian final | 780 train · 153 validation · 170 test |

| Kelas | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| aluminum | 49 | 9 | 11 | 69 |
| battery | 56 | 12 | 12 | 80 |
| cardboard | 58 | 12 | 12 | 82 |
| cigarette | 46 | 9 | 11 | 66 |
| e_waste | 53 | 10 | 11 | 74 |
| food_waste | 47 | 9 | 10 | 66 |
| glass | 58 | 12 | 12 | 82 |
| metal | 49 | 8 | 10 | 67 |
| organic | 51 | 11 | 12 | 74 |
| paper | 56 | 11 | 11 | 78 |
| plastic | 53 | 10 | 12 | 75 |
| rubber | 51 | 9 | 12 | 72 |
| styrofoam | 53 | 11 | 10 | 74 |
| textile | 49 | 9 | 12 | 70 |
| wood | 51 | 11 | 12 | 74 |
| **Total** | **780** | **153** | **170** | **1.103** |

Audit dataset mengeluarkan 29 gambar: 18 gambar kembar atau hampir kembar antar-split (MD5 dan pHash ≤ 5; salinan di validation/test dipindahkan, salinan train dipertahankan), 8 gambar non-foto (7 infografis food_waste dan 1 gambar metal), serta 3 gambar styrofoam di data train.

<p align="center">
  <img src="assets/sample_per_class.png" alt="Contoh satu gambar dari setiap kelas" width="700">
</p>

### Download

**Dataset:** [waste_dataset (OneDrive UMN)](https://multimedianusantara-my.sharepoint.com/:u:/g/personal/marcello_gizbert_student_umn_ac_id/IQCU8A1yjkgmRK4GGlHeeJOEAQ4sEVxco3mQlcegZjkmXAE)

Setelah diunduh, susun folder seperti berikut (folder ini tidak ikut di-push ke GitHub):
```
klasifikasi-sampah-blacky/
├── notebooks/
│   └── Project_Group5_Blacky.ipynb
└── waste_dataset/
    ├── raw/                  # gambar asli hasil scraping dan foto
    ├── clean/                # RGB, JPG, 224×224
    └── split/
        ├── train/            # 15 folder kelas
        ├── validation/       # 15 folder kelas
        └── test/             # 15 folder kelas
```

---

## 🏋️ Training

Seluruh proses ada di `notebooks/Project_Group5_Blacky.ipynb`. Hasil final berasal dari bagian **REVISI** notebook (setelah audit dataset).

| Parameter | Tahap 1: Transfer learning | Tahap 2: Fine-tuning |
|---|---|---|
| Backbone | MobileNetV2 / ResNet50 (ImageNet), dibekukan | 30 layer terakhir dibuka, BatchNorm tetap beku |
| Classifier head | GlobalAveragePooling2D → Dropout 0,3 → Dense 15 (softmax) | sama |
| Augmentasi | RandomFlip horizontal, RandomRotation 0,08, RandomZoom 0,1 | sama |
| Optimizer | Adam, learning rate 1e-3 | Adam, learning rate 1e-5 |
| Loss | Sparse categorical cross-entropy | sama |
| Batch size / epoch maks | 16 / 15 | 16 / 15 |
| Callbacks | EarlyStopping (val_loss, patience 5, restore best), ReduceLROnPlateau (factor 0,2, patience 2), ModelCheckpoint | sama |

Hardware: CPU (TensorFlow di Windows tanpa GPU).

Untuk membuat ulang model siap deploy dari hasil training (jalankan dari folder yang berisi `waste_model_results/` dan `waste_dataset/`):
```bash
python export_model.py
```
Untuk memeriksa ulang jumlah data, duplikat antar-split, dan semua checkpoint:
```bash
python tools/rerun_audit_blacky.py
```

---

## 📊 Results

### Poster

<p align="center">
  <img src="assets/poster_blacky.png" alt="Poster project klasifikasi jenis sampah Kelompok Blacky" width="600">
</p>

### Hasil testing (170 gambar test, dataset setelah audit)

| Metrik | MobileNetV2 | ResNet50 |
|---|---:|---:|
| Test loss | **0,9919** | 1,2216 |
| Accuracy | **0,7235** (123/170) | 0,6882 (117/170) |
| Precision (weighted) | **0,7262** | 0,7238 |
| Recall (weighted) | **0,7235** | 0,6882 |
| F1-score (weighted) | **0,7178** | 0,6839 |
| F1-score (macro) | **0,7118** | 0,6812 |
| Total parameter | 2.277.199 | 23.618.447 |

<p align="center">
  <img src="assets/mobilenetv2_training_curve.png" alt="Kurva accuracy dan loss MobileNetV2" width="800">
</p>

<p align="center">
  <img src="assets/confusion_matrix_mobilenetv2.png" alt="Confusion matrix MobileNetV2" width="520">
  <img src="assets/confusion_matrix_resnet50.png" alt="Confusion matrix ResNet50" width="520">
</p>

### Temuan utama

- **Kelas termudah:** cigarette (F1 0,95), wood (0,88), cardboard (0,86). **Tersulit:** paper (0,48), food_waste (0,47), metal (0,47).
- **Kesalahan paling sering:** food_waste → organic (4), paper → cardboard (3), battery → e_waste (3), metal → rubber (3). Aluminum dan metal tidak pernah tertukar pada MobileNetV2.
- **Level kelompok:** jika 15 kelas dikelompokkan menjadi Organik, Anorganik, dan B3/residu, 150 dari 170 prediksi MobileNetV2 (88,2%) sudah masuk kelompok yang benar.
- **Pengaruh audit:** sebelum gambar kembar antar-split dikeluarkan, accuracy terlihat ±74%. Angka final yang lebih rendah adalah angka yang lebih dapat dipercaya.
- **Fine-tuning** belum menaikkan hasil karena data latih hanya ±52 gambar per kelas, sehingga model cepat overfitting.

### Deployment

`export_model.py` diverifikasi pada 170 gambar test: prediksi model export identik dengan model hasil training (selisih probabilitas maksimum 0,0; accuracy 0,7235). Aplikasi `app.py` membaca gambar dengan pipeline yang sama persis seperti saat training.

---

## 🏗️ Project Structure

```
klasifikasi-sampah-blacky/
├── app.py                      # Aplikasi web Streamlit (file utama untuk Streamlit Cloud)
├── export_model.py             # Export model training → model siap deploy tanpa layer Lambda
├── requirements.txt            # Dependencies aplikasi (versi sudah dites)
├── requirements-training.txt   # Dependencies untuk menjalankan ulang notebook
├── deploy/
│   ├── waste_mobilenetv2.keras   # Model final MobileNetV2 (dipakai app.py)
│   ├── waste_mobilenetv2.tflite  # Versi TensorFlow Lite untuk perangkat kecil
│   └── class_names.txt           # Urutan 15 kelas
├── notebooks/
│   └── Project_Group5_Blacky.ipynb  # Preprocessing, EDA, audit, training, evaluasi
├── tools/
│   └── rerun_audit_blacky.py     # Cek ulang jumlah data, duplikat, dan semua checkpoint
└── assets/                       # Gambar untuk README, termasuk poster_blacky.png
```

---

## 📝 Citation

Project ini belum dipublikasikan sebagai paper. Jika ingin merujuk repository ini:

```bibtex
@misc{blacky2026wasteclassification,
  title  = {Klasifikasi Jenis Sampah Menggunakan Convolutional Neural Network (CNN) Berbasis MobileNetV2},
  author = {Froncesko, Ardiyan and Millian, Bryan and Gunawan, Charles and Louis, Hazel and Gizbert, Marcello},
  year   = {2026},
  note   = {Project IS794 Deep Learning, Program Studi Sistem Informasi, Universitas Multimedia Nusantara},
  howpublished = {\url{https://github.com/testis123first-lang/klasifikasi-sampah-blacky}}
}
```

Referensi utama:
1. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks,” in *Proc. IEEE/CVF CVPR*, 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474.
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE CVPR*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.
3. Y. Rayhan and A. P. Rifai, “Multi-class waste classification using convolutional neural network,” *Appl. Environ. Res.*, vol. 46, no. 2, Art. no. 021, 2024, doi: 10.35762/AER.2024021.
4. L. Yong, L. Ma, D. Sun, and L. Du, “Application of MobileNetV2 to waste classification,” *PLoS One*, vol. 18, no. 3, p. e0282336, 2023, doi: 10.1371/journal.pone.0282336.
5. S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.

---

## 🙏 Acknowledgments

- Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN).
- Dosen pengampu mata kuliah IS794 Deep Learning kelas IS794-D: [Nama Dosen].

---

## 📧 Contact

Kelompok Blacky, IS794-D, Program Studi Sistem Informasi, Universitas Multimedia Nusantara:

| Nama | NIM |
|---|---|
| Ardiyan Froncesko | 00000136795 |
| Bryan Millian | 00000126771 |
| Charles Gunawan | 00000118198 |
| Hazel Louis | 00000117599 |
| Marcello Gizbert | 00000099163 |

Untuk pertanyaan, buka *issue* di repository ini atau hubungi ketua kelompok: [email ketua]@student.umn.ac.id

---

## 📜 License

Project ini dibuat untuk keperluan akademik mata kuliah IS794 Deep Learning, Universitas Multimedia Nusantara, dan belum memakai lisensi open-source.
