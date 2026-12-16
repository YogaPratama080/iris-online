# 1. Menyiapkan alat yang dibutuhkan.
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 2. Mengambil contoh ukuran bunga dan jawaban jenisnya.
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

# 3. Memisahkan contoh untuk latihan dan contoh untuk ujian.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Menyiapkan urutan pengolahan ukuran dan penentuan jenis bunga.
model = Pipeline([
    ("pengolah_ukuran", StandardScaler()),
    ("penentu_jenis", KNeighborsClassifier(n_neighbors=5))
])

# 5. Menyiapkan model menggunakan contoh latihan.
model.fit(X_train, y_train)

# 6. Menguji model menggunakan contoh yang dipisahkan.
hasil_uji = model.predict(X_test)
akurasi = accuracy_score(y_test, hasil_uji)
print("Jumlah data latihan:", len(X_train))
print("Jumlah data ujian:", len(X_test))
print(f"Akurasi pada data ujian: {akurasi:.2%}")

# 7. Menyimpan model serta keterangan yang diperlukan aplikasi.
paket_model = {
    "model": model,
    "kolom": X.columns.tolist(),
    "nama_jenis": iris.target_names.tolist()
}
joblib.dump(paket_model, "model_iris.joblib")
print("Selesai. File model_iris.joblib sudah dibuat.")