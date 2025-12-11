import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ==========================================
# 1. LOAD DATA & EKSPLORASI AWAL
# ==========================================
print("Membaca data...")
df = pd.read_csv('heart_attack_prediction_indonesia.csv')

print(f"Ukuran awal data: {df.shape}")
print("\nInfo Data Awal:")
print(df.info())

# ==========================================
# 2. DATA CLEANING
# ==========================================
print("\n--- Memulai Data Cleaning ---")

# a. Cek Duplikat
jumlah_duplikat = df.duplicated().sum()
print(f"Jumlah data duplikat ditemukan: {jumlah_duplikat}")
if jumlah_duplikat > 0:
    df = df.drop_duplicates()
    print("Data duplikat telah dihapus.")

# b. Handling Missing Values (Nilai Kosong)
# Kita tahu kolom 'alcohol_consumption' banyak yang kosong
print("\nJumlah missing values per kolom:")
print(df.isnull().sum())

# Mengisi nilai kosong pada 'alcohol_consumption' dengan kategori 'Unknown'
# karena jumlahnya sangat banyak (>50%), menghapusnya akan menghilangkan banyak data.
df['alcohol_consumption'] = df['alcohol_consumption'].fillna('Unknown')
print("\nMissing values pada 'alcohol_consumption' telah diisi dengan 'Unknown'.")

# Pastikan tidak ada lagi missing values
print(f"Total missing values sekarang: {df.isnull().sum().sum()}")

# ==========================================
# 3. PREPROCESSING (Persiapan Data untuk AI)
# ==========================================
print("\n--- Memulai Preprocessing ---")

# Memisahkan Fitur (X) dan Target (y)
target_column = 'heart_attack'
X = df.drop(target_column, axis=1)
y = df[target_column]

# Identifikasi kolom numerik dan kategorikal otomatis
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print(f"Fitur Numerik: {len(numerical_features)} kolom")
print(f"Fitur Kategorikal: {len(categorical_features)} kolom")

# Membuat Pipeline untuk Preprocessing
# 1. Numerik: Standarisasi (StandardScaler) agar skala data sama (penting untuk KNN!)
# 2. Kategorikal: OneHotEncoder agar teks berubah menjadi angka (0/1)
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Membagi data menjadi Training (80%) dan Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nData berhasil dibagi menjadi Train dan Test.")

# ==========================================
# 4. MEMBANGUN MODEL (KNN 10 Terbaik)
# ==========================================
print("\n--- Melatih Model KNN (K=10) ---")

# Membuat Pipeline gabungan (Preprocessing -> Model KNN)
# n_neighbors=10 sesuai permintaan '10 terbaik' (10 tetangga terdekat)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier(n_neighbors=10))
])

# Melatih model
model.fit(X_train, y_train)
print("Model berhasil dilatih!")

# ==========================================
# 5. EVALUASI MODEL
# ==========================================
print("\n--- Evaluasi Hasil ---")

# Prediksi data test
y_pred = model.predict(X_test)

# Hitung Akurasi
akurasi = accuracy_score(y_test, y_pred)
print(f"Akurasi Model: {akurasi:.2%}")

# Tampilkan Laporan Klasifikasi Lengkap
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualisasi Confusion Matrix (Opsional)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.show() # Uncomment baris ini jika ingin melihat grafik