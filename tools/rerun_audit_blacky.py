"""
Skrip bantu audit ulang - Kelompok Blacky (IS794-D)
Jalankan dari folder yang berisi `waste_dataset/` dan `waste_model_results/`
(sama dengan lokasi notebook). Bisa juga ditempel per bagian ke sel notebook baru.

Kebutuhan: tensorflow, scikit-learn, numpy, pillow, imagehash, matplotlib

Yang dikerjakan:
  1. Menghitung ulang jumlah gambar per split dan kelas (harus 780 / 153 / 170).
  2. Mengecek ulang gambar hampir identik antar-split (pHash DAN dHash) setelah audit.
  3. Mengevaluasi SEMUA checkpoint di waste_model_results pada data test,
     termasuk resnet50_best.keras (ResNet50 tanpa fine-tuning) yang belum pernah diuji.
  4. Membuat grid contoh prediksi MobileNetV2 final (benar dan salah).
"""
from pathlib import Path
from itertools import combinations
import numpy as np

SPLIT_DIR = Path("waste_dataset/split")
MODEL_DIR = Path("waste_model_results")
EXT = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = (224, 224)


def load_trained(path):
    """Model training memakai layer Lambda(preprocess_input). File .keras hanya
    menyimpan NAMA fungsinya, jadi fungsinya diberikan lewat custom_objects."""
    import keras
    if "resnet" in Path(path).name.lower():
        from keras.applications.resnet50 import preprocess_input
    else:
        from keras.applications.mobilenet_v2 import preprocess_input
    return keras.models.load_model(path, safe_mode=False,
                                   custom_objects={"preprocess_input": preprocess_input})

# ---------------------------------------------------------------- 1. hitung data
def count_images():
    total = 0
    for split in ["train", "validation", "test"]:
        n = 0
        for cdir in sorted((SPLIT_DIR / split).iterdir()):
            if cdir.is_dir():
                n += sum(1 for f in cdir.iterdir() if f.suffix.lower() in EXT)
        print(f"{split:10s}: {n}")
        total += n
    print("TOTAL     :", total, "(laporan: 780 / 153 / 170 = 1.103)")


# ---------------------------------------------------------------- 2. near-duplicate
def near_duplicates(max_dist=5):
    import imagehash
    from PIL import Image
    recs = []
    for split in ["train", "validation", "test"]:
        for f in (SPLIT_DIR / split).rglob("*"):
            if f.suffix.lower() not in EXT:
                continue
            with Image.open(f) as im:
                im = im.convert("RGB")
                recs.append((split, f.parent.name, str(f), imagehash.phash(im), imagehash.dhash(im)))
    hits = []
    for a, b in combinations(recs, 2):
        if a[0] == b[0]:
            continue
        dp, dd = a[3] - b[3], a[4] - b[4]
        if dp <= max_dist or dd <= 4:
            hits.append((min(dp, dd), a[0], a[1], a[2], b[0], b[1], b[2]))
    hits.sort()
    print(f"\nKandidat mirip antar-split (pHash<={max_dist} atau dHash<=4): {len(hits)}")
    for h in hits[:40]:
        print(f"jarak {h[0]:2d} | {h[1]}/{h[2]}: {h[3]}\n         | {h[4]}/{h[5]}: {h[6]}")
    return hits


# ---------------------------------------------------------------- 3. evaluasi checkpoint
def evaluate_checkpoints():
    import tensorflow as tf
    import keras
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    test_ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "test", image_size=IMG_SIZE, batch_size=16,
        label_mode="int", shuffle=False)
    y_true = np.concatenate([y.numpy() for _, y in test_ds])

    rows = []
    for ckpt in sorted(MODEL_DIR.glob("*.keras")):
        model = load_trained(ckpt)
        loss, _ = model.evaluate(test_ds, verbose=0)
        y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        rows.append((ckpt.name, loss, accuracy_score(y_true, y_pred), p, r, f1))

    print(f"\n{'Checkpoint':40s} {'Loss':>7s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
    for name, loss, acc, p, r, f1 in rows:
        print(f"{name:40s} {loss:7.4f} {acc:7.4f} {p:7.4f} {r:7.4f} {f1:7.4f}")
    print("\nCatatan: jika resnet50_best.keras lebih baik dari resnet50_finetuned_best.keras,"
          " perbarui Tabel 9 dan subbab 7.2 laporan.")


# ---------------------------------------------------------------- 4. contoh prediksi
def prediction_grid(ckpt="mobilenetv2_finetuned_best.keras", n=10, out="contoh_prediksi_mobilenetv2.png"):
    import tensorflow as tf
    import keras
    import matplotlib.pyplot as plt

    test_ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "test", image_size=IMG_SIZE, batch_size=16, label_mode="int", shuffle=False)
    names = test_ds.class_names
    model = load_trained(MODEL_DIR / ckpt)
    imgs = np.concatenate([x.numpy() for x, _ in test_ds])
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    prob = model.predict(test_ds, verbose=0)
    y_pred = prob.argmax(1)

    rng = np.random.default_rng(42)
    right = rng.choice(np.where(y_true == y_pred)[0], n // 2, replace=False)
    wrong = rng.choice(np.where(y_true != y_pred)[0], n - n // 2, replace=False)
    idx = np.concatenate([right, wrong])

    fig, axes = plt.subplots(2, n // 2, figsize=(3.2 * n // 2, 7))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(imgs[i].astype("uint8"))
        ok = y_true[i] == y_pred[i]
        ax.set_title(f"Asli: {names[y_true[i]]}\nPrediksi: {names[y_pred[i]]}\n"
                     f"Confidence: {prob[i].max() * 100:.1f}%",
                     fontsize=9, color="green" if ok else "red")
        ax.axis("off")
    plt.suptitle("Contoh Prediksi MobileNetV2 Final (atas: benar, bawah: salah)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("Disimpan:", out)


if __name__ == "__main__":
    count_images()
    near_duplicates()
    evaluate_checkpoints()
    prediction_grid()
