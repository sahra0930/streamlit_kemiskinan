import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ========================
# KONFIGURASI HALAMAN
# ========================
st.set_page_config(
    page_title="Dashboard Kemiskinan Indonesia",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# INISIALISASI SESSION STATE UNTUK RIWAYAT
# ========================
if 'riwayat_prediksi' not in st.session_state:
    st.session_state.riwayat_prediksi = pd.DataFrame(columns=[
        'Provinsi', 'Kabupaten/Kota', 'Hasil Prediksi', 'Waktu'
    ])

# ========================
# CSS KUSTOM - THEME DRONE.IO
# ========================
st.markdown("""
<style>
    .stApp { background-color: #E9F1FA; }
    h1 { color: #00ABE4 !important; text-align: center; }
    h2, h3 { color: #00ABE4 !important; border-left: 4px solid #00ABE4; padding-left: 15px; }
    [data-testid="stSidebar"] { background-color: #FFFFFF; }
    .stButton > button { background: #00ABE4; color: white; border-radius: 30px; }
    .stButton > button:hover { background: #0095c4; }
    [data-testid="stMetric"] { background: #FFFFFF; border-radius: 16px; padding: 16px; }
    .dataframe th { background: #00ABE4 !important; color: white !important; }
</style>
""", unsafe_allow_html=True)

# ========================
# LOAD DATA & PREPROCESSING (SAMA PERSIS DENGAN TEMAN)
# ========================
@st.cache_data
def load_and_preprocess():
    # Baca CSV
    df = pd.read_csv(
        "Klasifikasi Tingkat Kemiskinan di Indonesia.csv", 
        sep=';',
        encoding='latin1'
    )
    
    # Hapus data kosong
    df = df.dropna()
    
    # Daftar kolom numerik (SAMA PERSIS DENGAN TEMAN)
    numeric_cols = [
        'Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)',
        'Rata-rata Lama Sekolah Penduduk 15+ (Tahun)',
        'Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)',
        'Indeks Pembangunan Manusia',
        'Umur Harapan Hidup (Tahun)',
        'Persentase rumah tangga yang memiliki akses terhadap sanitasi layak',
        'Persentase rumah tangga yang memiliki akses terhadap air minum layak',
        'Tingkat Pengangguran Terbuka',
        'Tingkat Partisipasi Angkatan Kerja',
        'PDRB atas Dasar Harga Konstan menurut Pengeluaran (Rupiah)'
    ]
    
    # Ganti koma dengan titik untuk kolom numerik
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '.', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Encoding kolom Provinsi dan Kab/Kota
    le_prov = LabelEncoder()
    le_kab = LabelEncoder()
    
    df['Provinsi'] = le_prov.fit_transform(df['Provinsi'])
    df['Kab/Kota'] = le_kab.fit_transform(df['Kab/Kota'])
    
    return df, le_prov, le_kab

# ========================
# LOAD DATA (EKSEKUSI)
# ========================
df, le_prov, le_kab = load_and_preprocess()

# ========================
# TRAINING MODEL
# ========================
@st.cache_resource
def train_model(data):
    target_col = "Klasifikasi Kemiskinan"
    
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    akurasi = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    return model, akurasi, cm, report, X_train.columns.tolist()

# ========================
# TRAINING MODEL (EKSEKUSI)
# ========================
model, akurasi, cm, report, feature_cols = train_model(df)

# ========================
# SIDEBAR
# ========================
with st.sidebar:
    st.markdown("<h2 style='text-align:center; color:#00ABE4;'>📊 Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Analisis Kemiskinan</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    menu = st.radio(
        "Pilih Menu",
        ["🏠 Home", "📊 Eksplorasi Data", "🤖 Training Model", "🔮 Prediksi", "📈 Visualisasi", "📜 Riwayat Analisis"]
    )
    
    if "🏠" in menu:
        menu = "Home"
    elif "📊" in menu:
        menu = "Eksplorasi Data"
    elif "🤖" in menu:
        menu = "Training Model"
    elif "🔮" in menu:
        menu = "Prediksi"
    elif "📈" in menu:
        menu = "Visualisasi"
    elif "📜" in menu:
        menu = "Riwayat Analisis"
    
    st.markdown("---")
    st.caption("© 2026 Dashboard Kemiskinan Indonesia")

# ========================
# HOME
# ========================
if menu == "Home":
    st.markdown("<h1>🏠 Dashboard Analisis Tingkat Kemiskinan Indonesia</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#666;'>Prediksi dan Analisis Data Kemiskinan dengan Machine Learning</p>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Data", f"{df.shape[0]} baris")
    with col2:
        st.metric("Total Kolom", f"{df.shape[1]} kolom")
    with col3:
        st.metric("Data Bersih", f"{df.dropna().shape[0]} baris")
    with col4:
        st.metric("Akurasi Model", f"{akurasi*100:.2f}%")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: white; border-radius: 16px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05);">
            <h3 style="color: #00ABE4; margin-top: 0;">✨ Fitur Dashboard</h3>
            <ul style="line-height: 1.8;">
                <li>📊 <strong>Eksplorasi Data</strong> - Lihat dan analisis dataset kemiskinan</li>
                <li>🤖 <strong>Training Model</strong> - Latih model Decision Tree</li>
                <li>🔮 <strong>Prediksi</strong> - Prediksi tingkat kemiskinan</li>
                <li>📈 <strong>Visualisasi</strong> - Grafik dan visualisasi data</li>
                <li>📜 <strong>Riwayat Analisis</strong> - Simpan hasil prediksi</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        akurasi_persen = akurasi * 100
        st.markdown(f"""
        <div style="background: white; border-radius: 16px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.05);">
            <h3 style="color: #00ABE4; margin-top: 0;">💡 Tentang Dashboard</h3>
            <p>Dashboard ini menggunakan algoritma <strong>Decision Tree Classifier</strong> untuk memprediksi tingkat kemiskinan di Indonesia.</p>
            <p><strong>🎯 Akurasi Model:</strong> <strong style="color:#00ABE4;">{akurasi_persen:.2f}%</strong></p>
            <p><strong>👩‍💻 Teknologi:</strong> Streamlit, Python, Scikit-learn</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    with st.expander("📋 Preview Data (10 baris pertama)"):
        df_preview = pd.read_csv("Klasifikasi Tingkat Kemiskinan di Indonesia.csv", sep=';', encoding='latin1')
        st.dataframe(df_preview.head(10), use_container_width=True)

# ========================
# EKSPLORASI DATA
# ========================
elif menu == "Eksplorasi Data":
    st.header("📊 Eksplorasi Data")
    
    # Tampilkan informasi data bersih
    st.success(f"📁 **Data Bersih (Setelah preprocessing):** {df.shape[0]} baris, {df.shape[1]} kolom")
    st.info(f"⚠️ Data yang dihapus karena kosong: **{999 - df.shape[0]} baris**")
    
    st.markdown("---")
    
    # Pilih tampilan dari data BERSIH (bukan data asli)
    tampilan = st.radio("Pilih tampilan:", ["5 Baris Pertama", "10 Baris Terakhir", "Random Sample", "Seluruh Data"], horizontal=True)
    
    if tampilan == "5 Baris Pertama":
        st.dataframe(df.head())
    elif tampilan == "10 Baris Terakhir":
        st.dataframe(df.tail(10))
    elif tampilan == "Random Sample":
        st.dataframe(df.sample(min(20, len(df))))
    else:
        st.dataframe(df)
    
    st.subheader("📊 Statistik Deskriptif")
    
    # Ambil kolom numerik dari data bersih
    numeric_cols_stats = df.select_dtypes(include=[np.number]).columns.tolist()
    
    st.write(f"**Jumlah kolom numerik:** {len(numeric_cols_stats)}")
    
    if len(numeric_cols_stats) > 0:
        st.dataframe(df[numeric_cols_stats].describe())
    else:
        st.warning("Tidak ada kolom numerik")
    
    # Tampilkan informasi tambahan tentang data yang dihapus
    with st.expander("ℹ️ Informasi Data yang Dihapus"):
        st.write(f"""
        - **Total data asli:** 999 baris
        - **Data bersih (setelah hapus None):** {df.shape[0]} baris  
        - **Data yang dihapus:** {999 - df.shape[0]} baris (karena memiliki nilai kosong/None)
        
        > **Catatan:** Data yang memiliki nilai kosong dihapus karena dapat mengganggu proses training model machine learning.
        """)

# ========================
# TRAINING MODEL
# ========================
elif menu == "Training Model":
    st.header("🤖 Hasil Training Model Decision Tree")
    st.success(f"✅ Akurasi Model: **{akurasi*100:.2f}%**")
    
    st.subheader("📊 Confusion Matrix")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Prediksi')
    ax.set_ylabel('Aktual')
    st.pyplot(fig)
    
    st.subheader("📋 Classification Report")
    st.text(report)
    
    pickle.dump(model, open("model.pkl", "wb"))
    st.success("💾 Model berhasil disimpan!")

# ========================
# PREDIKSI
# ========================
elif menu == "Prediksi":
    st.header("🔮 Prediksi Tingkat Kemiskinan")
    
    st.info("**0** → Tidak Miskin | **1** → Miskin")
    st.markdown("---")
    
    df_original = pd.read_csv("Klasifikasi Tingkat Kemiskinan di Indonesia.csv", sep=';', encoding='latin1')
    df_original = df_original.dropna()
    
    col1, col2 = st.columns(2)
    with col1:
        provinsi_list = sorted(df_original['Provinsi'].unique())
        provinsi_terpilih = st.selectbox("Pilih Provinsi", provinsi_list)
    
    kab_list = sorted(df_original[df_original['Provinsi'] == provinsi_terpilih]['Kab/Kota'].unique())
    with col2:
        kab_terpilih = st.selectbox("Pilih Kabupaten/Kota", kab_list)
    
    if st.button("🔍 Prediksi Sekarang", type="primary"):
        prov_encoded = le_prov.transform([provinsi_terpilih])[0]
        kab_encoded = le_kab.transform([kab_terpilih])[0]
        
        data_encoded = df[(df['Provinsi'] == prov_encoded) & (df['Kab/Kota'] == kab_encoded)]
        
        if len(data_encoded) > 0:
            X_pred = data_encoded[feature_cols].iloc[0:1]
            result = model.predict(X_pred)[0]
            
            if result == 1:
                st.error("📊 Hasil Prediksi: **MISKIN**")
                st.warning("⚠️ Wilayah ini diprediksi **MISKIN**")
                hasil_teks = "MISKIN"
            else:
                st.success("📊 Hasil Prediksi: **TIDAK MISKIN**")
                st.balloons()
                hasil_teks = "TIDAK MISKIN"
            
            data_baru = pd.DataFrame([{
                'Provinsi': provinsi_terpilih,
                'Kabupaten/Kota': kab_terpilih,
                'Hasil Prediksi': hasil_teks,
                'Waktu': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            }])
            st.session_state.riwayat_prediksi = pd.concat([st.session_state.riwayat_prediksi, data_baru], ignore_index=True)
            st.success("✅ Hasil prediksi telah disimpan ke riwayat!")

# ========================
# VISUALISASI
# ========================
elif menu == "Visualisasi":
    st.header("📈 Visualisasi Data")
    
    # Siapkan data bersih untuk visualisasi
    df_clean = df.copy()
    
    # Daftar kolom numerik dengan insight
    numeric_cols_viz = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # Hapus kolom yang sudah di-encode (Provinsi, Kab/Kota)
    exclude_viz = ['Provinsi', 'Kab/Kota']
    numeric_cols_viz = [col for col in numeric_cols_viz if col not in exclude_viz]
    
    if len(numeric_cols_viz) > 0:
        # Mapping nama kolom ke nama yang lebih ramah
        column_names = {
            'Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)': 'Persentase Penduduk Miskin',
            'Rata-rata Lama Sekolah Penduduk 15+ (Tahun)': 'Rata-rata Lama Sekolah',
            'Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)': 'Pengeluaran per Kapita',
            'Indeks Pembangunan Manusia': 'Indeks Pembangunan Manusia (IPM)',
            'Umur Harapan Hidup (Tahun)': 'Umur Harapan Hidup',
            'Persentase rumah tangga yang memiliki akses terhadap sanitasi layak': 'Akses Sanitasi Layak',
            'Persentase rumah tangga yang memiliki akses terhadap air minum layak': 'Akses Air Minum Layak',
            'Tingkat Pengangguran Terbuka': 'Tingkat Pengangguran Terbuka',
            'Tingkat Partisipasi Angkatan Kerja': 'Tingkat Partisipasi Angkatan Kerja',
            'PDRB atas Dasar Harga Konstan menurut Pengeluaran (Rupiah)': 'PDRB (Produk Domestik Regional Bruto)'
        }
        
        selected_col = st.selectbox("Pilih kolom untuk divisualisasi:", numeric_cols_viz)
        
        # Ambil nama pendek untuk tampilan
        display_name = column_names.get(selected_col, selected_col)
        
        # Ambil data kolom
        data_col = df_clean[selected_col].dropna()
        
        if len(data_col) > 0:
            # Hitung statistik
            mean_val = data_col.mean()
            median_val = data_col.median()
            min_val = data_col.min()
            max_val = data_col.max()
            std_val = data_col.std()
            
            # Tampilkan grafik
            fig, ax = plt.subplots(figsize=(12, 6))
            n, bins, patches = ax.hist(data_col, bins=20, edgecolor='black', color='#00ABE4', alpha=0.7)
            ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=2, label=f'Rata-rata: {mean_val:.2f}')
            ax.axvline(median_val, color='green', linestyle='dashed', linewidth=2, label=f'Median: {median_val:.2f}')
            ax.set_xlabel(display_name, fontsize=12)
            ax.set_ylabel("Frekuensi (Jumlah Kabupaten/Kota)", fontsize=12)
            ax.set_title(f"Distribusi {display_name} di Seluruh Kabupaten/Kota Indonesia", fontsize=14)
            ax.legend()
            st.pyplot(fig)
            
            # ========================
            # INSIGHT OTOMATIS
            # ========================
            st.markdown("---")
            st.subheader("💡 Insight & Interpretasi")
            
            # Tentukan insight berdasarkan kolom
            if 'Miskin' in selected_col or 'Penduduk Miskin' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>📊 Tentang Kemiskinan:</b><br>
                    • <b>Rata-rata</b> persentase penduduk miskin: <b>{mean_val:.2f}%</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f}% (daerah dengan kemiskinan terendah)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f}% (daerah dengan kemiskinan tertinggi)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin banyak penduduk miskin di daerah tersebut.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Sekolah' in selected_col or 'Pendidikan' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>📚 Tentang Pendidikan:</b><br>
                    • <b>Rata-rata</b> lama sekolah: <b>{mean_val:.2f} tahun</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f} tahun (akses pendidikan terbatas)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f} tahun (akses pendidikan baik)<br>
                    • <b>Interpretasi:</b> Standar pendidikan nasional adalah 9 tahun (lulus SMP). Semakin tinggi nilai, semakin baik kualitas pendidikan.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Pengeluaran' in selected_col or 'PDRB' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>💰 Tentang Ekonomi:</b><br>
                    • <b>Rata-rata</b> pengeluaran/PDRB: <b>Rp {mean_val:,.0f}</b><br>
                    • Nilai <b>terendah</b>: Rp {min_val:,.0f} (daya beli rendah)<br>
                    • Nilai <b>tertinggi</b>: Rp {max_val:,.0f} (daya beli tinggi)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin kuat perekonomian daerah tersebut.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'IPM' in selected_col or 'Pembangunan Manusia' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>🏥 Tentang Indeks Pembangunan Manusia (IPM):</b><br>
                    • <b>Rata-rata</b> IPM: <b>{mean_val:.2f}</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f} (kualitas hidup rendah)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f} (kualitas hidup tinggi)<br>
                    • <b>Interpretasi:</b> IPM mengukur kesehatan, pendidikan, dan standar hidup. Skala 0-100, semakin tinggi semakin baik.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Harapan Hidup' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>❤️ Tentang Kesehatan:</b><br>
                    • <b>Rata-rata</b> umur harapan hidup: <b>{mean_val:.2f} tahun</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f} tahun (layanan kesehatan kurang)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f} tahun (layanan kesehatan baik)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin baik layanan kesehatan dan kualitas hidup.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Pengangguran' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>💼 Tentang Ketenagakerjaan:</b><br>
                    • <b>Rata-rata</b> tingkat pengangguran: <b>{mean_val:.2f}%</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f}% (lapangan kerja baik)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f}% (lapangan kerja terbatas)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin sulit mencari pekerjaan di daerah tersebut.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Sanitasi' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>🚽 Tentang Sanitasi:</b><br>
                    • <b>Rata-rata</b> akses sanitasi layak: <b>{mean_val:.2f}%</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f}% (sanitasi buruk)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f}% (sanitasi baik)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin baik akses terhadap jamban sehat dan pengelolaan limbah.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Air Minum' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>💧 Tentang Akses Air Bersih:</b><br>
                    • <b>Rata-rata</b> akses air minum layak: <b>{mean_val:.2f}%</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f}% (krisis air bersih)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f}% (akses air bersih baik)<br>
                    • <b>Interpretasi:</b> Semakin tinggi nilai, semakin baik akses terhadap air bersih untuk kebutuhan sehari-hari.
                </div>
                """, unsafe_allow_html=True)
                
            elif 'Partisipasi' in selected_col:
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>👥 Tentang Partisipasi Angkatan Kerja:</b><br>
                    • <b>Rata-rata</b> tingkat partisipasi: <b>{mean_val:.2f}%</b><br>
                    • Nilai <b>terendah</b>: {min_val:.2f}% (banyak yang tidak bekerja/bersekolah)<br>
                    • Nilai <b>tertinggi</b>: {max_val:.2f}% (mayoritas penduduk aktif bekerja)<br>
                    • <b>Interpretasi:</b> Persentase penduduk usia kerja yang aktif bekerja atau mencari kerja.
                </div>
                """, unsafe_allow_html=True)
                
            else:
                # Insight default untuk kolom lain
                st.markdown(f"""
                <div style="background: #E9F1FA; border-radius: 12px; padding: 15px; border-left: 5px solid #00ABE4;">
                    <b>📊 Statistik Deskriptif:</b><br>
                    • <b>Rata-rata</b>: {mean_val:.2f}<br>
                    • <b>Median</b> (nilai tengah): {median_val:.2f}<br>
                    • <b>Standar Deviasi</b> (keragaman data): {std_val:.2f}<br>
                    • <b>Rentang nilai</b>: {min_val:.2f} - {max_val:.2f}<br>
                    • <b>Interpretasi:</b> Sebaran data menunjukkan variasi nilai antar kabupaten/kota di Indonesia.
                </div>
                """, unsafe_allow_html=True)
            
            # Tambahan insight tentang bentuk distribusi
            st.markdown("---")
            st.subheader("📈 Analisis Distribusi Data")
            
            # Tentukan kemiringan distribusi
            skewness = data_col.skew()
            if skewness > 0.5:
                distribusi = "**condong ke kanan** (positive skew)"
                penjelasan = "Sebagian besar kabupaten/kota memiliki nilai di bawah rata-rata, hanya sedikit yang memiliki nilai sangat tinggi."
            elif skewness < -0.5:
                distribusi = "**condong ke kiri** (negative skew)"
                penjelasan = "Sebagian besar kabupaten/kota memiliki nilai di atas rata-rata, hanya sedikit yang memiliki nilai sangat rendah."
            else:
                distribusi = "**hampir simetris**"
                penjelasan = "Nilai-nilai tersebar merata di sekitar rata-rata."
            
            st.markdown(f"""
            <div style="background: white; border-radius: 12px; padding: 15px;">
                <b>📐 Bentuk Distribusi:</b> {distribusi}<br>
                <b>🔍 Penjelasan:</b> {penjelasan}<br>
                <b>📌 Kesimpulan:</b> Terdapat <b>{len(data_col)} kabupaten/kota</b> yang dianalisis dengan nilai <b>terendah {min_val:.2f}</b> dan <b>tertinggi {max_val:.2f}</b>.
            </div>
            """, unsafe_allow_html=True)
            
        else:
            st.warning("Tidak cukup data untuk visualisasi")
    else:
        st.warning("Tidak ada kolom numerik untuk divisualisasikan")

# ========================
# RIWAYAT ANALISIS
# ========================
elif menu == "Riwayat Analisis":
    st.header("📜 Riwayat Hasil Analisis Prediksi")
    
    if len(st.session_state.riwayat_prediksi) > 0:
        st.dataframe(st.session_state.riwayat_prediksi)
        
        csv = st.session_state.riwayat_prediksi.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Riwayat (CSV)", csv, "riwayat_prediksi.csv", "text/csv")
        
        if st.button("🗑️ Hapus Semua Riwayat"):
            st.session_state.riwayat_prediksi = pd.DataFrame(columns=st.session_state.riwayat_prediksi.columns)
            st.rerun()
    else:
        st.info("Belum ada riwayat prediksi.")

# ========================
# FOOTER
# ========================
st.markdown("---")
st.markdown("<p style='text-align:center;'>Dashboard Analisis Tingkat Kemiskinan Indonesia | Data Sains | Kelompok 3</p>", unsafe_allow_html=True)