# 1. Menyiapkan alat dan judul aplikasi.
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Belajar Prediksi Iris")
st.title("Aplikasi Prediksi Jenis Bunga Iris")
st.write("Isi empat ukuran bunga dalam sentimeter (cm).")

# 2. Memastikan model tersedia, lalu membukanya.
if not Path("model_iris.joblib").is_file():
    st.error("Model belum tersedia. Selesaikan tahap pelatihan terlebih dahulu.")
    st.stop()

paket = joblib.load("model_iris.joblib")
model = paket["model"]

# 3. Membuat empat kotak isian dan sebuah tombol.
with st.form("form_bunga"):
    panjang_kelopak = st.number_input(
        "Panjang kelopak (cm)", min_value=0.1, value=5.1, step=0.1
    )
    lebar_kelopak = st.number_input(
        "Lebar kelopak (cm)", min_value=0.1, value=3.5, step=0.1
    )
    panjang_mahkota = st.number_input(
        "Panjang mahkota (cm)", min_value=0.1, value=1.4, step=0.1
    )
    lebar_mahkota = st.number_input(
        "Lebar mahkota (cm)", min_value=0.1, value=0.2, step=0.1
    )
    tombol = st.form_submit_button("Prediksi jenis bunga")

# 4. Menggunakan model ketika tombol ditekan.
if tombol:
    data_baru = pd.DataFrame(
        [[panjang_kelopak, lebar_kelopak, panjang_mahkota, lebar_mahkota]],
        columns=paket["kolom"]
    )
    kode_hasil = int(model.predict(data_baru)[0])
    nama_hasil = paket["nama_jenis"][kode_hasil]
    st.success(f"Perkiraan jenis bunga: Iris {nama_hasil}")

st.caption("Latihan untuk tiga jenis Iris: setosa, versicolor, dan virginica.")
st.caption("Gunakan pengukuran yang masuk akal; hasil merupakan perkiraan.")