# Deployment – Klasifikasi Jenis Sampah (Kelompok Blacky, IS794-D)

Aplikasi web Streamlit untuk model MobileNetV2 final (accuracy test 72,35%).
Pengguna mengunggah atau memotret sampah, lalu aplikasi menampilkan 3 kelas teratas dan confidence-nya.

## Isi repository

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi web Streamlit (file utama untuk Streamlit Community Cloud) |
| `requirements.txt` | Library yang dibutuhkan, versinya dikunci ke versi yang sudah dites |
| `deploy/waste_mobilenetv2.keras` | Model siap deploy (tanpa layer Lambda), dipakai `app.py` |
| `deploy/class_names.txt` | Urutan 15 kelas (alfabetis, sama dengan saat training) |
| `deploy/waste_mobilenetv2.tflite` | Opsional, untuk Android / Raspberry Pi (tidak dipakai `app.py`) |
| `export_model.py` | Skrip yang membuat isi folder `deploy/` dari model hasil training |

## Hasil verifikasi

`export_model.py` dijalankan pada `waste_model_results/mobilenetv2_finetuned_best.keras` dan 170 gambar `waste_dataset/split/test`:

```
Selisih probabilitas maksimum : 0.0
Prediksi identik              : True
Accuracy test (model export)  : 0.7235
```

Model TFLite juga memberi accuracy test 0,7235. Fungsi `prepare()` di `app.py` membaca gambar dengan cara yang sama persis
seperti `image_dataset_from_directory` saat training (`tf.io.decode_image` + `tf.image.resize` bilinear), sehingga 170 gambar test
yang diunggah lewat aplikasi juga menghasilkan accuracy 0,7235.

## Menjalankan di komputer sendiri

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Folder `deploy/` sudah berisi model, jadi `export_model.py` tidak perlu dijalankan lagi.

### Kalau ingin membuat ulang folder `deploy/`

Jalankan dari folder yang berisi `waste_model_results/` dan `waste_dataset/` (folder notebook):

```
python export_model.py
```

Catatan: layer Lambda di model training hanya menyimpan nama fungsi `preprocess_input`, jadi skrip memuat model dengan
`custom_objects={"preprocess_input": preprocess_input}`. Tanpa itu muncul error `Could not locate function 'preprocess_input'`.

## Deploy ke Streamlit Community Cloud (link publik gratis)

1. Push repository ini ke GitHub (`deploy/waste_mobilenetv2.keras` ±9,7 MB, aman untuk GitHub tanpa Git LFS).
2. Masuk ke share.streamlit.io dengan akun GitHub, klik **Create app**, pilih repository ini, branch `main`, file utama `app.py`.
3. Buka **Advanced settings** dan pilih Python **3.13** (versi yang dipakai saat pengujian), lalu **Deploy**.
4. Build pertama memakan beberapa menit karena TensorFlow cukup besar.
5. Link publik bisa dicantumkan di laporan dan dibuka saat presentasi.

## Untuk laporan (bagian Deployment)

Ambil screenshot:
- halaman awal aplikasi,
- satu contoh prediksi benar dengan confidence tinggi,
- satu contoh saat model kurang yakin (muncul peringatan foto ulang).

Catatan: ambang confidence 60% di `app.py` masih nilai awal. Sebaiknya ditentukan dari data validation.
