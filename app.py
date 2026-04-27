import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="🫀",
    layout="wide"
)

# ── Load model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

FEATURE_COLS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# ── Header ───────────────────────────────────────────────────
st.title("🫀 Heart Disease Risk Predictor")
st.markdown("**ECON 3916 Final Project** — Predicting cardiac disease presence from routine clinical exam data.")

st.warning(
    "⚠️ **Clinical Disclaimer:** This tool is for educational purposes only. "
    "It is a decision-support aid, not a clinical diagnosis. "
    "All predictions must be reviewed by a qualified physician.",
    icon="⚠️"
)

st.markdown("---")

# ── Sidebar: Patient Input ────────────────────────────────────
st.sidebar.header("Patient Input Parameters")
st.sidebar.markdown("Adjust the sliders and dropdowns below to match the patient's clinical values.")

age       = st.sidebar.slider("Age (years)", 29, 77, 55)
sex       = st.sidebar.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp        = st.sidebar.selectbox(
    "Chest Pain Type",
    options=[0, 1, 2, 3],
    format_func=lambda x: {0: "0 – Typical Angina", 1: "1 – Atypical Angina",
                            2: "2 – Non-Anginal Pain", 3: "3 – Asymptomatic"}[x]
)
trestbps  = st.sidebar.slider("Resting Blood Pressure (mm Hg)", 90, 200, 130)
chol      = st.sidebar.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
fbs       = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes"
)
restecg   = st.sidebar.selectbox(
    "Resting ECG Result",
    options=[0, 1, 2],
    format_func=lambda x: {0: "0 – Normal", 1: "1 – ST-T Abnormality", 2: "2 – LV Hypertrophy"}[x]
)
thalach   = st.sidebar.slider("Maximum Heart Rate Achieved", 70, 210, 150)
exang     = st.sidebar.selectbox(
    "Exercise-Induced Angina",
    options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes"
)
oldpeak   = st.sidebar.slider("ST Depression (Oldpeak)", 0.0, 6.2, 1.0, step=0.1)
slope     = st.sidebar.selectbox(
    "Slope of Peak Exercise ST Segment",
    options=[0, 1, 2],
    format_func=lambda x: {0: "0 – Upsloping", 1: "1 – Flat", 2: "2 – Downsloping"}[x]
)
ca        = st.sidebar.selectbox("Number of Major Vessels (Fluoroscopy)", options=[0, 1, 2, 3])
thal      = st.sidebar.selectbox(
    "Thalassemia",
    options=[1, 2, 3],
    format_func=lambda x: {1: "1 – Fixed Defect", 2: "2 – Normal", 3: "3 – Reversible Defect"}[x]
)

# ── Prediction ───────────────────────────────────────────────
input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                             thalach, exang, oldpeak, slope, ca, thal]],
                           columns=FEATURE_COLS)

pred_proba = model.predict_proba(input_data)[0][1]
pred_label = "Disease Likely" if pred_proba >= 0.5 else "No Disease Likely"

# Uncertainty from tree variance (std of individual tree predictions)
tree_preds = np.array([tree.predict_proba(input_data)[0][1] for tree in model.estimators_])
uncertainty = tree_preds.std()
ci_low  = max(0.0, pred_proba - 1.96 * uncertainty)
ci_high = min(1.0, pred_proba + 1.96 * uncertainty)

# ── Main layout ──────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.metric(
        label="Predicted Disease Probability",
        value=f"{pred_proba:.1%}",
        delta=f"95% CI: [{ci_low:.1%}, {ci_high:.1%}]",
        delta_color="off"
    )
    if pred_proba >= 0.5:
        st.error(f"**{pred_label}** — Consider cardiology referral.")
    else:
        st.success(f"**{pred_label}** — Continue routine monitoring.")

with col2:
    st.metric("Model Uncertainty (Tree Std Dev)", f"±{uncertainty:.3f}")
    st.caption("Uncertainty reflects variance across the 200 decision trees in the Random Forest ensemble.")

with col3:
    st.metric("Prediction Confidence", f"{abs(pred_proba - 0.5) / 0.5:.0%}")
    st.caption("How far the prediction is from the 0.5 decision boundary.")

st.markdown("---")

# ── Gauge chart ──────────────────────────────────────────────
st.subheader("Risk Gauge")

fig, ax = plt.subplots(figsize=(7, 3.5), subplot_kw=dict(aspect='equal'))

theta_start = np.pi
theta_end   = 0

# Draw colored arc background
for i, (start_t, end_t, color) in enumerate([
    (np.pi,       np.pi * 2/3,  '#2ecc71'),   # Low risk (green)
    (np.pi * 2/3, np.pi * 1/3,  '#f39c12'),   # Medium risk (orange)
    (np.pi * 1/3, 0,             '#e74c3c'),   # High risk (red)
]):
    theta = np.linspace(start_t, end_t, 100)
    ax.plot(np.cos(theta), np.sin(theta), color=color, lw=18, alpha=0.85, solid_capstyle='butt')

# Needle
needle_angle = np.pi * (1 - pred_proba)
ax.annotate(
    '', xy=(0.62 * np.cos(needle_angle), 0.62 * np.sin(needle_angle)),
    xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=2.5)
)
ax.plot(0, 0, 'o', color='#2c3e50', markersize=8, zorder=5)

# Labels
ax.text(-0.95,  0.08, '0%',   ha='center', fontsize=9, color='#555')
ax.text(-0.45, -0.25, '33%',  ha='center', fontsize=9, color='#555')
ax.text( 0.45, -0.25, '67%',  ha='center', fontsize=9, color='#555')
ax.text( 0.95,  0.08, '100%', ha='center', fontsize=9, color='#555')
ax.text(0, -0.45, f'{pred_proba:.1%}', ha='center', fontsize=18, fontweight='bold', color='#2c3e50')
ax.text(0, -0.65, 'Predicted Risk', ha='center', fontsize=10, color='#777')

# CI bar
ci_start_angle = np.pi * (1 - ci_high)
ci_end_angle   = np.pi * (1 - ci_low)
theta_ci = np.linspace(ci_start_angle, ci_end_angle, 60)
ax.plot(0.55 * np.cos(theta_ci), 0.55 * np.sin(theta_ci),
        color='#2c3e50', lw=4, alpha=0.35, label=f'95% CI [{ci_low:.0%}–{ci_high:.0%}]')

ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-0.8, 1.1)
ax.axis('off')

patches = [
    mpatches.Patch(color='#2ecc71', label='Low Risk (0–33%)'),
    mpatches.Patch(color='#f39c12', label='Medium Risk (33–67%)'),
    mpatches.Patch(color='#e74c3c', label='High Risk (67–100%)'),
]
ax.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.5, 0.05),
          ncol=3, fontsize=8, framealpha=0.5)

plt.tight_layout()
st.pyplot(fig)

# ── Feature contribution table ───────────────────────────────
st.markdown("---")
st.subheader("Input Summary")
labels = {
    'age': 'Age', 'sex': 'Sex', 'cp': 'Chest Pain Type',
    'trestbps': 'Resting BP (mm Hg)', 'chol': 'Cholesterol (mg/dl)',
    'fbs': 'Fasting Blood Sugar >120', 'restecg': 'Resting ECG',
    'thalach': 'Max Heart Rate', 'exang': 'Exercise Angina',
    'oldpeak': 'ST Depression', 'slope': 'ST Slope',
    'ca': 'Fluoroscopy Vessels', 'thal': 'Thalassemia'
}
summary = pd.DataFrame({
    'Feature': [labels[c] for c in FEATURE_COLS],
    'Value': input_data.iloc[0].values
})
st.dataframe(summary.set_index('Feature'), use_container_width=True)

st.markdown("---")
st.caption(
    "**Model:** Random Forest (200 trees, max_depth=6) trained on UCI Heart Disease Dataset (Cleveland, N=295). "
    "5-fold CV ROC-AUC reported in project report. "
    "**Predictive importance only — no causal claims are made.**"
)
