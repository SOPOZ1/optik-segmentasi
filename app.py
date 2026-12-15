import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmentasi Pelanggan Optik", page_icon="👓", layout="wide")
MODEL_PATH = Path(__file__).parent / "model_kmeans_optik.pth"
JSON_PATH = Path(__file__).parent / "model_kmeans_optik.json"   # salinan model tanpa torch

REKOMENDASI = {
    "tinggi": "Tawarkan lensa progresif/premium, paket frame + lensa, dan program loyalitas VIP.",
    "hemat": "Tawarkan promo frame ekonomis, paket hemat lensa standar, dan kupon kunjungan ulang agar frekuensi datang naik.",
}


@st.cache_resource
def load_model():
    # 1) utamakan file .pth (butuh torch); 2) kalau torch tidak terpasang, pakai .json
    if MODEL_PATH.exists():
        try:
            import torch
            return torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        except ImportError:
            pass
    m = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    m["cluster_names"] = {int(k): v for k, v in m["cluster_names"].items()}
    m["profil"] = {int(k): v for k, v in m["profil"].items()}
    return m


def build_features(df: pd.DataFrame, m: dict) -> np.ndarray:
    num = df[m["num_cols"]].astype(float).copy()
    num["Total_Pembelian_Rp"] = np.log1p(num["Total_Pembelian_Rp"])
    x_num = (num.values - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])
    idx = {p: i for i, p in enumerate(m["produk"])}
    cat = np.zeros((len(df), len(idx)))
    for r, p in enumerate(df["Jenis_Produk"]):
        if p in idx:
            cat[r, idx[p]] = 1.0
    return np.hstack([x_num, cat])


def predict(df: pd.DataFrame, m: dict):
    X = build_features(df, m)
    C = np.array(m["centroids"])
    dist = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
    return dist.argmin(axis=1), dist


def segment_info(cluster: int, m: dict):
    name = m["cluster_names"][cluster]
    rec = REKOMENDASI["tinggi"] if cluster == m["high_cluster"] else REKOMENDASI["hemat"]
    return name, rec


st.title("👓 Segmentasi Pelanggan Toko Optik")
st.caption("Aplikasi K-Means (K=2) untuk mengelompokkan pelanggan berdasarkan usia, frekuensi kunjungan, "
           "total pembelian, dan jenis produk.")

if not (MODEL_PATH.exists() or JSON_PATH.exists()):
    st.error("File model_kmeans_optik.pth tidak ditemukan. Taruh file model di folder yang sama dengan app.py.")
    st.stop()

m = load_model()

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi 1 Pelanggan", "📁 Prediksi Banyak (CSV)", "ℹ️ Tentang Model"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        usia = st.slider("Usia", 10, 80, 35)
        frek = st.slider("Frekuensi kunjungan per tahun", 1, 10, 3)
    with c2:
        total = st.number_input("Total pembelian (Rp)", min_value=0, value=500_000, step=50_000)
        produk = st.selectbox("Jenis produk", m["produk"])

    if st.button("Prediksi Segmen", type="primary"):
        row = pd.DataFrame([{"Usia": usia, "Frekuensi_Kunjungan_per_Tahun": frek,
                             "Total_Pembelian_Rp": total, "Jenis_Produk": produk}])
        lab, dist = predict(row, m)
        name, rec = segment_info(int(lab[0]), m)
        st.success(f"Segmen: **{name}** (Cluster {int(lab[0])})")
        st.info(f"💡 Rekomendasi: {rec}")
        st.write("Jarak ke centroid:",
                 {f"Cluster {i}": round(float(d), 3) for i, d in enumerate(dist[0])})

with tab2:
    st.write("Upload CSV dengan kolom: `Usia`, `Frekuensi_Kunjungan_per_Tahun`, `Total_Pembelian_Rp`, `Jenis_Produk`.")
    up = st.file_uploader("Pilih file CSV", type="csv")
    if up:
        data = pd.read_csv(up)
        need = m["num_cols"] + ["Jenis_Produk"]
        miss = [c for c in need if c not in data.columns]
        if miss:
            st.error(f"Kolom kurang: {miss}")
        else:
            lab, _ = predict(data, m)
            data["Cluster"] = lab
            data["Segmen"] = [m["cluster_names"][int(c)] for c in lab]
            st.dataframe(data, use_container_width=True)
            st.bar_chart(data["Segmen"].value_counts())
            st.download_button("Download hasil", data.to_csv(index=False).encode(),
                               "hasil_segmentasi.csv", "text/csv")

with tab3:
    mt = m["metrics"]
    a, b, c = st.columns(3)
    a.metric("Silhouette", mt["silhouette"])
    b.metric("Davies-Bouldin", mt["davies_bouldin"])
    c.metric("Calinski-Harabasz", mt["calinski_harabasz"])
    st.subheader("Profil Cluster (data training)")
    prof = pd.DataFrame(m["profil"]).T
    prof.index = [f"{i} - {m['cluster_names'][i]}" for i in prof.index]
    prof.columns = ["Jumlah", "Rata Usia", "Rata Kunjungan/Tahun", "Rata Pembelian (Rp)"]
    st.dataframe(prof.round(1), use_container_width=True)
    st.caption("Preprocessing: log1p pada Total_Pembelian_Rp → StandardScaler → one-hot Jenis_Produk → K-Means.")
