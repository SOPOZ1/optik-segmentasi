# Segmentasi Pelanggan Toko Optik (K-Means)

Aplikasi Streamlit untuk memprediksi segmen pelanggan optik memakai model K-Means (K=2)
hasil Tugas Besar Part 2 (Machine Learning).

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
- `app.py` — aplikasi (User Interface)
- `model_kmeans_optik.pth` — model hasil training di Google Colab (butuh `pip install torch`)
- `model_kmeans_optik.json` — salinan model yang sama, dipakai otomatis jika torch tidak terpasang
- `export_model_colab.py` — kode untuk mengekspor model dari Colab
- `requirements.txt` — dependensi

## Fitur
- Prediksi segmen 1 pelanggan + rekomendasi
- Prediksi banyak pelanggan lewat upload CSV
- Informasi metrik & profil cluster

Nama: Naufal Rifki Pradana | NPM: 202343501534
