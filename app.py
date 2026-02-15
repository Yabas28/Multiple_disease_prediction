import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Multiple Disease Prediction",
    layout="wide"
)

st.title("🩺 Multiple Disease Prediction System")
st.markdown("### Disease prediction using Machine Learning")

# ---------------- LOAD MODELS (CACHE) ---------------- #
@st.cache_resource

def load_model(path):
    return joblib.load(path)
# def load_model(path):
#   return pickle.load(open(path, "rb"))

kidney_model = load_model("E:/github/Disease_prediction/models/Kidney_Xg_pline.pkl")
liver_model = load_model("E:/github/Disease_prediction/models/liver_xgb_2_pline.pkl")
parkinson_model = load_model("E:/github/Disease_prediction/models/parkinson_xgb_pipeline.pkl")

# ---------------- SIDEBAR ---------------- #
disease = st.sidebar.selectbox(
    "Select Disease",
    ["Kidney Disease", "Liver Disease", "Parkinson Disease"]
)

# ==========================================================
# ================== KIDNEY DISEASE ========================
# ==========================================================
if disease == "Kidney Disease":

    st.header("Kidney Disease Prediction")

    col1, col2 = st.columns(2)

    with col1:
        htn = st.selectbox("Hypertension", ["yes", "no"])
        dm = st.selectbox("Diabetes Mellitus", ["yes", "no"])
        cad = st.selectbox("Coronary Artery Disease", ["yes", "no"])
        appet = st.selectbox("Appetite", ["good", "poor"])
        pe = st.selectbox("Pedal Edema", ["yes", "no"])
        ane = st.selectbox("Anemia", ["yes", "no"])

    with col2:
        rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
        pc = st.selectbox("Pus Cell", ["normal", "abnormal"])
        pcc = st.selectbox("Pus Cell Clumps", ["present", "notpresent"])
        ba = st.selectbox("Bacteria", ["present", "notpresent"])

# PASS DATA AS DATAFRAME (IMPORTANT)

# If you trained using sklearn model (not numpy-only model),
# you should pass a DataFrame, not numpy array.

    if st.button("Predict Kidney Disease"):
        input_data = pd.DataFrame([{
            "rbc": rbc,
            "pc": pc,
            "pcc": pcc,
            "ba": ba,
            "htn": htn,
            "dm": dm,
            "cad": cad,
            "appet": appet,
            "pe": pe,
            "ane": ane}])
                    
        input_data = np.array(input_data)
        prediction = kidney_model.predict(input_data)[0]
        probability = kidney_model.predict_proba(input_data)[0][1]

        st.subheader("Result")

        if probability > 0.7:
            st.error(f"High Risk ⚠ ({probability*100:.2f}%)")
        elif probability > 0.4 and probability <= 0.7:
            st.warning(f"Moderate Risk ⚠ ({probability*100:.2f}%)")
        else:
            st.success(f"Low Risk ✅ ({probability*100:.2f}%)")

# ==========================================================
# ================== LIVER DISEASE =========================
# ==========================================================
elif disease == "Liver Disease":

    st.header("Liver Disease Prediction")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1)
        total_bilirubin = st.number_input("Total Bilirubin")
        direct_bilirubin = st.number_input("Direct Bilirubin")
        alkaline_phosphotase = st.number_input("Alkaline Phosphotase")

    with col2:
        alt = st.number_input("Alamine Aminotransferase")
        ast = st.number_input("Aspartate Aminotransferase")
        albumin = st.number_input("Albumin")
        agr = st.number_input("Albumin and Globulin Ratio")

    if st.button("Predict Liver Disease"):

        input_data = pd.DataFrame([{
            "Age": age,
            "Total_Bilirubin": total_bilirubin,
            "Direct_Bilirubin": direct_bilirubin,
            "Alkaline_Phosphotase": alkaline_phosphotase,
            "Alamine_Aminotransferase": alt,
            "Aspartate_Aminotransferase": ast,
            "Albumin": albumin,
            "Albumin_and_Globulin_Ratio": agr
        }])

        prediction = liver_model.predict(input_data)[0]
        probability = liver_model.predict_proba(input_data)[0][1]

        st.subheader("Result")

        if probability > 0.7:
            st.error(f"High Risk ⚠ ({probability*100:.2f}%)")
        elif probability > 0.4:
            st.warning(f"Moderate Risk ⚠ ({probability*100:.2f}%)")
        else:
            st.success(f"Low Risk ✅ ({probability*100:.2f}%)")

# ==========================================================
# ================== PARKINSON DISEASE =====================
# ==========================================================
elif disease == "Parkinson Disease":

    st.header("Parkinson Disease Prediction")

    col1, col2 = st.columns(2)


    with col1:
        fo = st.number_input("MDVP:Fo(Hz)")
        fhi = st.number_input("MDVP:Fhi(Hz)")
        rap = st.number_input("MDVP:RAP")
        jitter_ddp = st.number_input("Jitter:DDP")

    with col2:
        shimmer_apq5 = st.number_input("Shimmer:APQ5")
        spread1 = st.number_input("spread1")
        mdvp_apq = st.number_input("MDVP:APQ")
        ppe = st.number_input("PPE")

    if st.button("Predict Parkinson Disease"):
        # List of all features the model expects
        all_features = [
            "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)",
            "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
            "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
            "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "spread1",
            "spread2", "D2", "PPE"
        ]

        input_data = pd.DataFrame([{
            "MDVP:Fo(Hz)": fo,
            "MDVP:Fhi(Hz)": fhi,
            "MDVP:RAP": rap,
            "Jitter:DDP": jitter_ddp,
            "Shimmer:APQ5": shimmer_apq5,
            "spread1": spread1,
            "MDVP:APQ": mdvp_apq,
            "PPE": ppe
        }])

        # Fill missing features with 0 (or median if you know it)
        for f in all_features:
            if f not in input_data.columns:
                input_data[f] = 0

        # Reorder columns to match training
        input_data = input_data[all_features]
        
        prediction = parkinson_model.predict(input_data)[0]
        probability = parkinson_model.predict_proba(input_data)[0][1]

        st.subheader("Result")

        if probability > 0.7:
            st.error(f"High Risk ⚠ ({probability*100:.2f}%)")
        elif probability > 0.4:
            st.warning(f"Moderate Risk ⚠ ({probability*100:.2f}%)")
        else:
            st.success(f"Low Risk ✅ ({probability*100:.2f}%)")

# ---------------- FOOTER ---------------- #
st.markdown("---")
st.markdown("Developed using Machine Learning & Streamlit")