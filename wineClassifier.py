import os
import json
import re
import joblib
import numpy as np
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()



st.set_page_config(page_title="Wine Classifier", layout="wide")

MODEL_PATH = "wine_model.pkl"
SCALER_PATH = "wine_scaler.pkl"
RANGES_PATH = "wine_feature_ranges.json"
 
features = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash",
            "magnesium", "flavanoids", "color_intensity", "hue", "proline"]
 
class_labels = {0: "Class 1 (High Quality)", 1: "Class 2 (Medium Quality)", 2: "Class 3 (Lower Quality)"}



@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    ranges = {
        "alcohol":           {"min": 11.03, "max": 14.83, "mean": 13.0},
        "malic_acid":        {"min": 0.74,  "max": 5.8,   "mean": 2.34},
        "ash":               {"min": 1.36,  "max": 3.23,  "mean": 2.37},
        "alcalinity_of_ash": {"min": 10.6,  "max": 30.0,  "mean": 19.49},
        "magnesium":         {"min": 70.0,  "max": 162.0, "mean": 99.74},
        "flavanoids":        {"min": 0.34,  "max": 5.08,  "mean": 2.03},
        "color_intensity":   {"min": 1.28,  "max": 13.0,  "mean": 5.06},
        "hue":               {"min": 0.48,  "max": 1.71,  "mean": 0.96},
        "proline":           {"min": 278.0, "max": 1680.0,"mean": 746.89},
    }
    return model, scaler, ranges
 
 
model, scaler, ranges = load_model()


def ml_predict(values):
    arr = np.array([[values[f] for f in features]])
    arr_sc = scaler.transform(arr)
    pred_class = model.predict(arr_sc)[0]
    proba = model.predict_proba(arr_sc)[0]
    return int(pred_class), proba
 


def llm_predict(values):
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
 
    prompt = (
        f"You are a wine quality expert. Given the following chemical measurements of a wine sample, "
        f"classify it into one of three classes:\n"
        f"- Class 0: High quality wine (rich flavors, well-balanced)\n"
        f"- Class 1: Medium quality wine (average characteristics)\n"
        f"- Class 2: Lower quality wine (less desirable traits)\n\n"
        f"Wine measurements:\n"
        f"- Alcohol: {values['alcohol']}%\n"
        f"- Malic acid: {values['malic_acid']} g/L\n"
        f"- Ash: {values['ash']} g/L\n"
        f"- Alcalinity of ash: {values['alcalinity_of_ash']} mEq/L\n"
        f"- Magnesium: {values['magnesium']} mg/L\n"
        f"- Flavanoids: {values['flavanoids']} (phenolic compound index)\n"
        f"- Color intensity: {values['color_intensity']}\n"
        f"- Hue: {values['hue']}\n"
        f"- Proline: {values['proline']} mg/L\n\n"
        f"Respond with a JSON object only:\n"
        f'{{\"class\": <0, 1, or 2>, \"confidence\": \"<high/medium/low>\", \"reasoning\": \"<one sentence explanation>\"}}'
    )
 
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=200,
        messages=[
            {"role": "system", "content": "You are a wine quality expert. Respond only with valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
 
    text = re.sub(r"```json|```", "", resp.choices[0].message.content.strip()).strip()
    parsed = json.loads(text)
    return int(parsed["class"]), parsed.get("confidence", ""), parsed.get("reasoning", "")
 
 
st.title("Wine Quality Classifier")
st.markdown("Enter wine chemical properties below to get predictions from both a trained ML model and an LLM.")


st.sidebar.header("Wine Feature Input")

inputs = {}
for feat in features:
    r = ranges[feat]
    label = feat.replace("_", " ").title()
    step = 0.01 if r["max"] - r["min"] < 10 else (1.0 if r["max"] - r["min"] < 100 else 10.0)
    inputs[feat] = st.sidebar.number_input(
        label=label,
        min_value=float(r["min"]),
        max_value=float(r["max"]),
        value=float(r["mean"]),
        step=step,
        format="%.2f",
    )

predict_btn = st.sidebar.button("Predict", type="primary", use_container_width=True)

st.subheader("Input Summary")
col_a, col_b, col_c = st.columns(3)
feat_chunks = [features[:3], features[3:6], features[6:]]
for col, chunk in zip([col_a, col_b, col_c], feat_chunks):
    with col:
        for f in chunk:
            col.metric(f.replace("_", " ").title(), f"{inputs[f]:.2f}")
 
st.divider()



if predict_btn:
    col1, col2 = st.columns(2)
 
    with col1:
        st.subheader("ML Model Prediction")
        with st.spinner("Running Random Forest..."):
            ml_class, ml_proba = ml_predict(inputs)
 
        st.success(f"Predicted: **{class_labels[ml_class]}**")
        st.write("Class probabilities:")
        for i, prob in enumerate(ml_proba):
            st.progress(float(prob), text=f"{class_labels[i]}: {prob:.1%}")
 
    with col2:
        st.subheader("LLM Prediction")
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            st.error("OPENAI_API_KEY not set in .env file.")
        else:
            with st.spinner("Asking GPT..."):
                try:
                    llm_class, llm_conf, llm_reason = llm_predict(inputs)
                    st.success(f"Predicted: **{class_labels[llm_class]}**")
                    st.write(f"Confidence: **{llm_conf}**")
                    st.info(f"Reasoning: {llm_reason}")
                except Exception as e:
                    st.error(f"LLM error: {e}")
 
    st.divider()
    st.subheader("Comparison")
 
    try:
        if ml_class == llm_class:
            st.success("Both models agree on the prediction.")
        else:
            st.warning(f"Models disagree — ML: {class_labels[ml_class]} | LLM: {class_labels[llm_class]}")
    except Exception:
        pass
 
else:
    st.info("Adjust the feature values in the sidebar and click Predict.")