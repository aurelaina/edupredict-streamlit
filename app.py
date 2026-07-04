import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Konfigurasi Halaman Web
st.set_page_config(page_title="EduPredict AI", page_icon="🎓", layout="centered")

st.title("🎓 EduPredict: Sistem Prediksi Kelulusan Siswa")
st.write("Aplikasi prediksi kelulusan siswa berdasarkan waktu belajar dan jumlah absensi.")
st.write("---")

# 2. Load Model dan Scaler
@st.cache_resource
def load_models():
    # Pastikan nama file pkl di bawah ini sudah persis sama dengan yang ada di folder kamu
    model = joblib.load('model_student_logistic.pkl')
    scaler = joblib.load('scaler_student.pkl')
    return model, scaler

try:
    model, scaler = load_models()
except Exception as e:
    st.error(f"Gagal memuat model atau scaler. Error: {e}")

st.subheader("📝 Masukkan Data Akademik Siswa:")

# Input pengguna untuk fitur utama
studytime = st.selectbox(
    "Waktu Belajar Mingguan:",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "Kurang dari 2 Jam (< 2 jam)",
        2: "Cukup (2 - 5 jam)",
        3: "Intensif (5 - 10 jam)",
        4: "Sangat Intensif (> 10 jam)"
    }[x]
)

absences = st.number_input("Jumlah Absensi / Ketidakhadiran (Hari):", min_value=0, max_value=93, value=0, step=1)

# 3. Proses Prediksi saat Tombol Diklik
if st.button("🚀 Analisis Kelulusan Siswa", use_container_width=True):
    try:
        # Karena scaler kamu membaca 33 fitur, kita buat template data kosong (nol) untuk 33 kolom
        # Jumlah fitur disesuaikan dengan n_features_in_ dari scaler kamu yaitu 33
        kolom_lengkap = [
            'school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu',
            'Mjob', 'Fjob', 'reason', 'guardian', 'traveltime', 'studytime', 'failures',
            'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet',
            'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences',
            'G1', 'G2', 'G3'
        ]
        
        # Buat data dummy diisi angka 0 sebanyak 33 kolom
        input_data = np.zeros((1, len(kolom_lengkap)))
        input_df = pd.DataFrame(input_data, columns=kolom_lengkap)
        
        # Isi nilai studytime dan absences sesuai input pengguna di web
        input_df['studytime'] = studytime
        input_df['absences'] = absences
        
        # Lakukan transformasi skala dengan scaler asli kamu
        input_scaled = scaler.transform(input_df)
        
        # Ambil hanya kolom studytime (indeks 13) dan absences (indeks 29) untuk dimasukkan ke model
        X_model = input_scaled[:, [13, 29]]
        
        # Prediksi menggunakan model logistic
        prediction = model.predict(X_model)
        prediction_proba = model.predict_proba(X_model)
        
        st.write("---")
        st.subheader("📊 Hasil Analisis Prediksi:")
        
        if prediction[0] == 1:
            st.success("🎉 **Status: DIPREDIKSI LULUS**")
            st.metric(label="Probabilitas Kelulusan", value=f"{prediction_proba[0][1] * 100:.2f}%")
            st.balloons()
        else:
            st.error("❌ **Status: DIPREDIKSI TIDAK LULUS (Berisiko)**")
            st.metric(label="Probabilitas Kelulusan", value=f"{prediction_proba[0][1] * 100:.2f}%")
            st.warning("Rekomendasi: Siswa memerlukan intervensi bimbingan belajar tambahan.")
            
    except Exception as error_prediksi:
        st.error(f"Terjadi kesalahan saat memproses data: {error_prediksi}")