import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==============================================================================
# 1. LOAD MODEL
# ==============================================================================
# Kita load model Decision Tree yang udah di-optimize pake GridSearchCV tadi
model = joblib.load('decision_tree_gridsearch.pkl')

# ==============================================================================
# 2. SETUP HALAMAN WEB
# ==============================================================================
st.set_page_config(page_title="Prediksi Diabetes Apps", page_icon="🏥")

st.title("🏥 Aplikasi Prediksi Diabetes")
st.write("Model: **Optimized Decision Tree (GridSearchCV)**")
st.write("Silakan isi data pasien di panel sebelah kiri untuk melihat hasil prediksi.")
st.write("---")

# ==============================================================================
# 3. SIDEBAR INPUT (TEMPAT USER NGISI DATA)
# ==============================================================================
st.sidebar.header("📝 Masukkan Data Pasien")

def user_input_features():
    # --- INPUT A: KATEGORI (Pilih-pilih) ---
    gender = st.sidebar.selectbox("Jenis Kelamin", ("Female", "Male", "Other"))
    
    # Mapping untuk Rokok (Sesuai urutan abjad/LabelEncoder)
    # Urutan: No Info, current, ever, former, never, not current
    smoking_options = ["never", "No Info", "current", "former", "ever", "not current"]
    smoking = st.sidebar.selectbox("Riwayat Merokok", smoking_options)
    
    hypertension = st.sidebar.selectbox("Hipertensi (Darah Tinggi)?", ("Tidak", "Ya"))
    heart_disease = st.sidebar.selectbox("Penyakit Jantung?", ("Tidak", "Ya"))

    # --- INPUT B: ANGKA (Ketik/Geser) ---
    age = st.sidebar.slider("Umur", 0, 100, 30)
    bmi = st.sidebar.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=95.0, value=25.0)
    hba1c = st.sidebar.number_input("HbA1c Level", min_value=3.0, max_value=9.0, value=5.5)
    glucose = st.sidebar.number_input("Gula Darah (Blood Glucose Level)", min_value=50, max_value=300, value=100)

    # ==========================================================================
    # 4. PREPROCESSING (UBAH INPUT JADI ANGKA)
    # ==========================================================================
    # Karena model dilatih pake angka (0,1,2..), kita harus ubah input user yg teks jadi angka
    # Mapping ini HARUS SAMA dengan logika LabelEncoder pas training!
    
    # 1. Gender: Female=0, Male=1, Other=2
    gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
    
    # 2. Smoking: (Urutan Alphabetical ASCII: N(o Info) < c < e < f < n < not)
    # No Info=0, current=1, ever=2, former=3, never=4, not current=5
    smoking_map = {
        'No Info': 0, 
        'current': 1, 
        'ever': 2, 
        'former': 3, 
        'never': 4, 
        'not current': 5
    }
    
    # 3. Penyakit (Ya=1, Tidak=0)
    hyp_val = 1 if hypertension == "Ya" else 0
    heart_val = 1 if heart_disease == "Ya" else 0

    # Masukin semua ke dalam DataFrame (Urutan kolom harus SAMA PERSIS kayak pas Training!)
    # Urutan di dataset lu: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level
    data = {
        'gender': gender_map[gender],
        'age': age,
        'hypertension': hyp_val,
        'heart_disease': heart_val,
        'smoking_history': smoking_map[smoking],
        'bmi': bmi,
        'HbA1c_level': hba1c,
        'blood_glucose_level': glucose
    }
    
    features = pd.DataFrame(data, index=[0])
    return features

# Panggil fungsi input di atas
input_df = user_input_features()

# Tampilin inputan user di layar utama biar bisa dicek ulang
st.subheader("📋 Data yang Dimasukkan:")
st.write(input_df)

# ==============================================================================
# 5. TOMBOL PREDIKSI & HASIL
# ==============================================================================
if st.button("🔍 PREDIKSI SEKARANG"):
    # Lakukan prediksi pake model
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    st.write("---")
    st.subheader("🩺 Hasil Analisa:")

    if prediction[0] == 1:
        # Jika hasil 1 (Diabetes)
        prob_persen = probability[0][1] * 100
        st.error(f"⚠️ **TERINDIKASI DIABETES**")
        st.write(f"Tingkat Kepercayaan Model: **{prob_persen:.2f}%**")
        st.warning("Saran: Segera konsultasikan ke dokter untuk pemeriksaan lebih lanjut.")
    else:
        # Jika hasil 0 (Tidak Diabetes)
        prob_persen = probability[0][0] * 100
        st.success(f"✅ **SEHAT (TIDAK DIABETES)**")
        st.write(f"Tingkat Kepercayaan Model: **{prob_persen:.2f}%**")
        st.balloons()