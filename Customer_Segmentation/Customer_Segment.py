import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🎯",
    layout="wide"
)

# LOAD MODEL FILES
BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "scaler_v1.pkl", "rb") as f:
    sc = pickle.load(f)

with open(BASE_DIR / "kmeans_v1.pkl", "rb") as f:
    kmean = pickle.load(f)

with open(BASE_DIR / "feature.pkl", "rb") as f:
    feature = pickle.load(f)

# CUSTOM CSS
st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 5px;
}
.subtitle {
    font-size: 17px;
    color: #666666;
    margin-bottom: 25px;
}
.section-title {
    font-size: 25px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 15px;
}
.result-title {
    font-size: 24px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown(
    '<div class="main-title">🎯 Customer Segmentation Using K-Means</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict the customer segment based on transactional and delivery characteristics.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# INPUT SECTION
st.markdown(
    '<div class="section-title">📋 Customer Order Details</div>',
    unsafe_allow_html=True
)

user_inputs = []
user_data = {}

columns = st.columns(3)

for i, col in enumerate(feature):
    current_column = columns[i % 3]

    with current_column:
        label = col.replace("_", " ").title()

        value = st.number_input(
            label,
            step=1.0,
            key=f"input_{col}"
        )

        user_inputs.append(value)
        user_data[col] = value

st.write("")

# PREDICTION BUTTON
button_col1, button_col2, button_col3 = st.columns([1, 2, 1])

with button_col2:
    predict_button = st.button(
        "🎯 Predict Customer Segment",
        use_container_width=True
    )

# PREDICTION
if predict_button:

    data = np.array(user_inputs).reshape(1, -1)
    scaled_data = sc.transform(data)
    cluster = kmean.predict(scaled_data)[0]

    meanings = {
        0: "🟢 Cluster 0 – Regular-value purchases with high review scores and moderate shipping time",
        1: "🟡 Cluster 1 – High-value purchases with high price and freight cost and longer shipping time",
        2: "🔵 Cluster 2 – Regular-value purchases with high review scores and shorter shipping time",
        3: "🟣 Cluster 3 – Regular-value purchases with very low review scores and moderate shipping time"
    }

    # RESULT
    st.divider()

    st.markdown(
        '<div class="result-title">📊 Segmentation Result</div>',
        unsafe_allow_html=True
    )

    st.success(f"🎯 Predicted Customer Segment: Cluster {cluster}")

    # INTERPRETATION
    st.markdown("### 💡 Cluster Interpretation")

    st.info(
        meanings.get(
            cluster,
            "No interpretation available for this cluster."
        )
    )

    # ENTERED DATA
    st.markdown("### 📋 Entered Customer Data")

    result_df = pd.DataFrame([user_data])

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

# FOOTER
st.divider()

st.caption(
    "Machine Learning Model: K-Means Clustering | "
    "Built with Python, Scikit-learn, Pandas, NumPy and Streamlit"
)
