import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Spesies Penguin (SVM)", layout="centered")
st.title("Klasifikasi Spesies Penguin (SVM)")
st.write("Masukkan ukuran morfologi dan jenis kelamin penguin untuk memprediksi spesiesnya.")

@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)

artifact = load_artifact("penguin_svm_artifact.joblib")
svm_model = artifact["model"]
scaler = artifact["scaler"]
num_cols = artifact["num_cols"]
feature_cols = artifact["feature_cols"]
species_labels = artifact["species_labels"]

culmen_length = st.number_input("Panjang Paruh/Culmen Length (mm) 25-70", min_value=25.0, max_value=70.0, value=45.0, step=0.1)
culmen_depth = st.number_input("Ketebalan Paruh/Culmen Depth (mm) 10-25", min_value=10.0, max_value=25.0, value=17.5, step=0.1)
flipper_length = st.number_input("Panjang Sirip/Flipper Length (mm) 160-250", min_value=160.0, max_value=250.0, value=200.0, step=1.0)
body_mass = st.number_input("Massa Tubuh/Body Mass (g) 2000-7000", min_value=2000.0, max_value=7000.0, value=4300.0, step=50.0)
sex = st.selectbox("Sex", options=["MALE", "FEMALE"])

if st.button("Prediksi Spesies"):
    raw_df = pd.DataFrame([{
        "culmen_length_mm": culmen_length,
        "culmen_depth_mm": culmen_depth,
        "flipper_length_mm": flipper_length,
        "body_mass_g": body_mass,
        "sex": sex,
    }])

    # Normalisasi fitur numerik menggunakan scaler yang tersimpan
    num_scaled = pd.DataFrame(
        scaler.transform(raw_df[num_cols]),
        columns=num_cols,
    )

    # Encoding kolom kategorikal sesuai struktur kolom saat training (mis. sex_MALE)
    cat_encoded = pd.get_dummies(raw_df[["sex"]], drop_first=True, dtype=float)
    final_x = pd.concat([num_scaled, cat_encoded], axis=1).reindex(
        columns=feature_cols, fill_value=0.0
    )

    pred_idx = int(svm_model.predict(final_x)[0])
    st.success(f"Prediksi Spesies: **{species_labels[pred_idx]}**")
