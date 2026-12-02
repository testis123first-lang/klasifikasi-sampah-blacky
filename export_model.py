"""
LANGKAH 1 - Export model untuk deployment (Kelompok Blacky, IS794-D)

Jalankan di laptop/folder yang sama dengan notebook, yaitu folder yang berisi
`waste_model_results/` dan `waste_dataset/`. Bisa dijalankan sebagai skrip:

    python export_model.py

atau ditempel ke satu sel baru di akhir notebook.

Kenapa perlu di-export ulang?
Model di notebook memakai layer Lambda(preprocess_input). Layer Lambda disimpan
sebagai bytecode Python, sehingga sulit dimuat di komputer/versi Python lain dan
butuh safe_mode=False. Skrip ini menyusun ulang model inference yang SETARA
tanpa Lambda dan tanpa augmentasi:
    preprocess_input MobileNetV2  ==  x / 127.5 - 1  ==  Rescaling(1/127.5, offset=-1)
Bobot backbone dan Dense dipakai ulang langsung dari model hasil training.

Hasil:
    deploy/waste_mobilenetv2.keras   -> dipakai app.py (Streamlit)
    deploy/waste_mobilenetv2.tflite  -> opsional, untuk Android / Raspberry Pi
"""
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras

SOURCE_MODEL = Path("waste_model_results/mobilenetv2_finetuned_best.keras")
TEST_DIR = Path("waste_dataset/split/test")
OUT_DIR = Path("deploy")
OUT_DIR.mkdir(exist_ok=True)

# 1) Muat model hasil training (Lambda -> butuh safe_mode=False, hanya untuk file milik sendiri).
#    Layer Lambda di file .keras hanya menyimpan NAMA fungsi "preprocess_input", jadi fungsinya
#    harus diberikan lewat custom_objects; tanpa ini muncul "Could not locate function 'preprocess_input'".
from keras.applications.mobilenet_v2 import preprocess_input

trained = keras.models.load_model(
    SOURCE_MODEL, safe_mode=False, custom_objects={"preprocess_input": preprocess_input}
)
trained.summary()

# 2) Ambil backbone MobileNetV2 dan layer Dense terakhir dari model hasil training
backbone = next(l for l in trained.layers if l.name.startswith("mobilenetv2"))
classifier = [l for l in trained.layers if isinstance(l, keras.layers.Dense)][-1]

# 3) Susun model inference: tanpa augmentasi, tanpa Lambda, tanpa Dropout
inputs = keras.Input(shape=(224, 224, 3), name="image")
x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)
x = backbone(x, training=False)
x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
outputs = classifier(x)
infer = keras.Model(inputs, outputs, name="waste_mobilenetv2_infer")

# 4) Cek: prediksi kedua model pada data test harus sama persis
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=(224, 224), batch_size=16, label_mode="int", shuffle=False
)
class_names = test_ds.class_names
y_true = np.concatenate([y.numpy() for _, y in test_ds])
p_old = trained.predict(test_ds, verbose=0)
p_new = infer.predict(test_ds, verbose=0)

print("\nSelisih probabilitas maksimum :", float(np.abs(p_old - p_new).max()))
print("Prediksi identik              :", bool((p_old.argmax(1) == p_new.argmax(1)).all()))
print("Accuracy test (model export)  :", round(float((p_new.argmax(1) == y_true).mean()), 4),
      "(laporan: 0,7235)")

# 5) Simpan
infer.save(OUT_DIR / "waste_mobilenetv2.keras")
(OUT_DIR / "class_names.txt").write_text("\n".join(class_names), encoding="utf-8")

# 6) Opsional: TensorFlow Lite (untuk aplikasi mobile / perangkat kecil)
converter = tf.lite.TFLiteConverter.from_keras_model(infer)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
(OUT_DIR / "waste_mobilenetv2.tflite").write_bytes(converter.convert())

for f in sorted(OUT_DIR.iterdir()):
    print(f"{f.name:32s} {f.stat().st_size / 1e6:6.2f} MB")
print("\nSelesai. Jalankan aplikasi dengan:  streamlit run app.py")
