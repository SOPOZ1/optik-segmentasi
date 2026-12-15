# ==== COLAB: copy SEMUA isi file ini ke 1 sel baru, lalu Run ====
# Versi mandiri: tidak butuh variabel dari Part 2 (df / km).
import os, json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from google.colab import files

NUM_COLS = ["Usia", "Frekuensi_Kunjungan_per_Tahun", "Total_Pembelian_Rp"]

# 1) Load dataset (kalau belum ada di Colab, akan minta upload CSV)
path = "dataset_pelanggan_optik_kmeans.csv"
if not os.path.exists(path):
    up = files.upload()
    path = next(iter(up))
df = pd.read_csv(path, encoding="utf-8-sig")
print("Data:", df.shape)

# 2) Preprocessing sama seperti Part 2
K_ = df[NUM_COLS].copy()
K_["Total_Pembelian_Rp"] = np.log1p(K_["Total_Pembelian_Rp"])
scaler = StandardScaler().fit(K_)
produk = sorted(df["Jenis_Produk"].unique())          # urutan sama dengan get_dummies
X_cat = np.column_stack([(df["Jenis_Produk"] == p).astype(float) for p in produk])
X = np.hstack([scaler.transform(K_), X_cat])
print("Shape fitur:", X.shape)                         # harus (120, 10)

# 3) Latih ulang K-Means final (K=2) dengan parameter terbaik Part 2
km = KMeans(n_clusters=2, init="k-means++", n_init=10,
            algorithm="lloyd", random_state=42).fit(X)
df["Cluster"] = km.labels_

# 4) Nama cluster otomatis: rata-rata pembelian tertinggi = bernilai tinggi
mean_beli = df.groupby("Cluster")["Total_Pembelian_Rp"].mean()
high = int(mean_beli.idxmax())
names = {int(c): ("Pelanggan Bernilai Tinggi" if int(c) == high else "Pelanggan Hemat")
         for c in mean_beli.index}

profil = df.groupby("Cluster").agg(
    jumlah=("Usia", "size"),
    rata_usia=("Usia", "mean"),
    rata_kunjungan=("Frekuensi_Kunjungan_per_Tahun", "mean"),
    rata_pembelian=("Total_Pembelian_Rp", "mean"))
print(profil.round(1))

bundle = {
    "num_cols": NUM_COLS,
    "produk": produk,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "centroids": km.cluster_centers_.tolist(),
    "cluster_names": names,
    "high_cluster": high,
    "profil": {int(c): {k: float(v) for k, v in row.items()} for c, row in profil.iterrows()},
    "metrics": {"silhouette": 0.337, "davies_bouldin": 1.169, "calinski_harabasz": 71.9, "k": 2},
}

# 5) Simpan .pth
torch.save(bundle, "model_kmeans_optik.pth")

# 6) Sanity check
pred = np.linalg.norm(X[:, None, :] - km.cluster_centers_[None], axis=2).argmin(1)
print("Cocok dengan model asli:", (pred == km.labels_).all())

# Salinan .json supaya aplikasi bisa jalan tanpa torch (mis. Python versi baru)
with open("model_kmeans_optik.json", "w", encoding="utf-8") as f:
    json.dump(bundle, f, ensure_ascii=False)

files.download("model_kmeans_optik.pth")   # <- screenshot ini untuk tugas
files.download("model_kmeans_optik.json")  # <- taruh juga di folder proyek
