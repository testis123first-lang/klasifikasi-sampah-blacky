"""
LANGKAH 2 - Aplikasi web klasifikasi sampah (Kelompok Blacky, IS794-D)

Jalankan:   streamlit run app.py
Butuh file: deploy/waste_mobilenetv2.keras  (hasil export_model.py)
"""
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).parent / "deploy" / "waste_mobilenetv2.keras"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.60  # di bawah ini aplikasi menyarankan foto ulang

# Urutan HARUS sama dengan urutan folder saat training (alfabetis)
CLASS_NAMES = [
    "aluminum", "battery", "cardboard", "cigarette", "e_waste",
    "food_waste", "glass", "metal", "organic", "paper",
    "plastic", "rubber", "styrofoam", "textile", "wood",
]
LABEL_ID = {
    "aluminum": "Aluminium", "battery": "Baterai", "cardboard": "Kardus",
    "cigarette": "Puntung rokok", "e_waste": "Sampah elektronik",
    "food_waste": "Sisa makanan", "glass": "Kaca", "metal": "Logam",
    "organic": "Sampah organik", "paper": "Kertas", "plastic": "Plastik",
    "rubber": "Karet", "styrofoam": "Styrofoam", "textile": "Tekstil", "wood": "Kayu",
}

st.set_page_config(page_title="Klasifikasi Jenis Sampah", page_icon="♻️", layout="centered")


@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def load_model():
    import keras  # import di sini agar halaman tetap tampil cepat
    return keras.models.load_model(MODEL_PATH)


def prepare(data: bytes, img: Image.Image) -> np.ndarray:
    """Sama persis dengan pipeline training (image_dataset_from_directory):
    tf.io.decode_image -> tf.image.resize bilinear 224x224, nilai 0-255.
    Decoder JPEG dan resize PIL memberi piksel yang sedikit berbeda (accuracy test
    turun 0,7235 -> 0,7176), jadi PIL hanya dipakai untuk foto ber-tag rotasi EXIF
    (foto HP) dan format yang tidak bisa dibaca TensorFlow.
    Normalisasi ke [-1, 1] sudah ada di dalam model."""
    import tensorflow as tf

    upright = img.getexif().get(0x0112, 1) == 1  # 0x0112 = tag Orientation EXIF
    try:
        if not upright:
            raise ValueError("perlu rotasi EXIF")
        arr = tf.io.decode_image(data, channels=3, expand_animations=False)
    except Exception:
        arr = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    return tf.image.resize(arr, IMG_SIZE, method="bilinear").numpy()[None, ...]


st.title("♻️ Klasifikasi Jenis Sampah")
st.caption("MobileNetV2 + transfer learning · 15 kelas · Kelompok Blacky, IS794-D UMN")

if not MODEL_PATH.exists():
    st.error(f"File model tidak ditemukan: `{MODEL_PATH}`. Jalankan `python export_model.py` dulu.")
    st.stop()

tab_upload, tab_camera = st.tabs(["Unggah foto", "Kamera"])
with tab_upload:
    uploaded = st.file_uploader("Pilih foto sampah", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    captured = st.camera_input("Ambil foto")

source = uploaded or captured
if source is None:
    st.info("Unggah foto atau ambil foto satu jenis sampah untuk mulai.")
    st.stop()

data = source.getvalue()
image = Image.open(source)
col_img, col_res = st.columns([1, 1])
with col_img:
    st.image(ImageOps.exif_transpose(image), width="stretch")

probs = load_model().predict(prepare(data, image), verbose=0)[0]
top3 = np.argsort(probs)[::-1][:3]
best, best_p = CLASS_NAMES[top3[0]], float(probs[top3[0]])

with col_res:
    if best_p >= CONFIDENCE_THRESHOLD:
        st.success(f"**{LABEL_ID[best]}** ({best})")
    else:
        st.warning(f"Model kurang yakin. Tebakan teratas: **{LABEL_ID[best]}** ({best}). "
                   "Coba foto ulang dengan objek lebih jelas dan latar polos.")
    st.metric("Confidence", f"{best_p * 100:.1f}%")
    st.write("**3 kemungkinan teratas**")
    for i in top3:
        st.progress(float(probs[i]), text=f"{LABEL_ID[CLASS_NAMES[i]]} · {probs[i] * 100:.1f}%")

with st.expander("Tentang model"):
    st.markdown(
        "- Arsitektur: MobileNetV2 (ImageNet) + fine-tuning 30 layer terakhir\n"
        "- Data: 1.103 gambar, 15 kelas (780 train / 153 validation / 170 test)\n"
        "- Hasil test: accuracy 72,35%, weighted F1-score 0,7178\n"
        "- Kelas paling sulit: paper, food_waste, metal. Hasil prediksi bisa salah, "
        "jadi gunakan sebagai alat bantu, bukan keputusan akhir."
    )
