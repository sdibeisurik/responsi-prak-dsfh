import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Pelatihan Logistic Regression", layout="wide")
st.title("🔧 Pelatihan Model Logistic Regression")
st.write("Upload dataset, atur parameter, latih model, lihat evaluasi, lalu unduh hasilnya.")

# -----------------------------
# 1. Upload Dataset
# -----------------------------
st.header("1️⃣ Upload Dataset")
uploaded_file = st.file_uploader("Upload file CSV dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Preview Data")
    st.dataframe(df.head())
    st.write(f"Jumlah baris: **{df.shape[0]}**, Jumlah kolom: **{df.shape[1]}**")

    # -----------------------------
    # 2. Pilih Target & Fitur
    # -----------------------------
    st.header("2️⃣ Pilih Kolom Target dan Fitur")
    all_columns = df.columns.tolist()
    target_col = st.selectbox("Pilih kolom target (label)", all_columns, index=len(all_columns) - 1)
    feature_cols = st.multiselect(
        "Pilih kolom fitur",
        [c for c in all_columns if c != target_col],
        default=[c for c in all_columns if c != target_col],
    )

    if target_col and feature_cols:
        X = df[feature_cols].copy()
        y = df[target_col].copy()

        # Encode fitur non-numerik (one-hot) bila ada
        non_numeric_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        if non_numeric_cols:
            st.info(f"Kolom fitur non-numerik terdeteksi dan akan di-encode (one-hot): {non_numeric_cols}")
            X = pd.get_dummies(X, columns=non_numeric_cols, drop_first=True)

        # Encode target bila masih string/kategori
        target_classes = None
        if y.dtype == "object" or str(y.dtype) == "category" or y.dtype == bool:
            y_cat = y.astype("category")
            target_classes = list(y_cat.cat.categories)
            y = y_cat.cat.codes

        # Tangani missing value sederhana
        if X.isnull().sum().sum() > 0:
            st.warning("Terdapat nilai kosong pada fitur, akan diisi dengan median kolom masing-masing.")
            X = X.fillna(X.median(numeric_only=True))

        # -----------------------------
        # 3. Split Data
        # -----------------------------
        st.header("3️⃣ Pengaturan Split Data")
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Proporsi data testing", 0.1, 0.5, 0.2, 0.05)
        with col2:
            random_state = st.number_input("Random state", value=42, step=1)

        # -----------------------------
        # 4. Parameter Model
        # -----------------------------
        st.header("4️⃣ Parameter Model Logistic Regression")
        col3, col4 = st.columns(2)
        with col3:
            C_value = st.number_input("C (regularization strength)", min_value=0.001, value=1.0, step=0.1)
            max_iter = st.number_input("Max Iterations", min_value=100, value=1000, step=100)
        with col4:
            penalty = st.selectbox("Penalty", ["l2", "l1", "elasticnet", "none"], index=0)
            solver = st.selectbox("Solver", ["lbfgs", "liblinear", "saga"], index=0)

        penalty_param = None if penalty == "none" else penalty

        # -----------------------------
        # 5. Latih Model
        # -----------------------------
        st.header("5️⃣ Latih Model")
        if st.button("🚀 Latih Model"):
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state, stratify=y
                )

                model = LogisticRegression(
                    C=C_value,
                    max_iter=max_iter,
                    penalty=penalty_param,
                    solver=solver,
                )
                model.fit(X_train, y_train)

                st.session_state["trained_model"] = model
                st.session_state["X_test"] = X_test
                st.session_state["y_test"] = y_test
                st.session_state["feature_cols"] = list(X.columns)
                st.session_state["target_classes"] = target_classes

                st.success("✅ Model berhasil dilatih!")
            except Exception as e:
                st.error(f"Terjadi kesalahan saat melatih model: {e}")

        # -----------------------------
        # 6. Evaluasi Model
        # -----------------------------
        if "trained_model" in st.session_state:
            st.header("6️⃣ Evaluasi Model")
            model = st.session_state["trained_model"]
            X_test = st.session_state["X_test"]
            y_test = st.session_state["y_test"]

            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            st.metric("Akurasi", f"{acc:.2%}")

            st.text("Classification Report")
            st.text(classification_report(y_test, y_pred))

            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)

            # Koefisien model
            st.subheader("Koefisien Model")
            coef_df = pd.DataFrame({
                "Fitur": st.session_state["feature_cols"],
                "Koefisien": model.coef_[0]
            }).sort_values(by="Koefisien", key=abs, ascending=False)
            st.dataframe(coef_df)

            # -----------------------------
            # 7. Unduh Model
            # -----------------------------
            st.header("7️⃣ Unduh Model Hasil Pelatihan")
            model_bytes = pickle.dumps(model)
            st.download_button(
                label="💾 Unduh Model (.pkl)",
                data=model_bytes,
                file_name="Logistic_Regression_trained.pkl",
                mime="application/octet-stream",
            )
    else:
        st.info("Silakan pilih kolom target dan minimal satu kolom fitur.")
else:
    st.info("⬆️ Silakan upload file CSV terlebih dahulu untuk memulai.")