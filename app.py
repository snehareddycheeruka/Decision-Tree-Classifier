# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

/* Main Background */

.stApp {
    background: linear-gradient(to right, #f8fbff, #eef4ff);
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #5f27cd, #341f97);
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main Header */

.main-header {
    font-size: 65px;
    font-weight: 800;
    text-align: center;
    color: #341f97;
    margin-top: -20px;
}

.sub-header {
    text-align: center;
    font-size: 80px;
    color: #555;
    margin-bottom: 30px;
}

/* Cards */

.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* Labels */

.stNumberInput label {
    font-size: 18px !important;
    font-weight: 700 !important;
    color: #222 !important;
}

/* Input Boxes */

.stNumberInput div[data-baseweb="input"] {
    border-radius: 10px !important;
    border: 2px solid #dcdde1 !important;
}

/* Buttons */

.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 12px;
    background: linear-gradient(to right, #5f27cd, #00a8ff);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

/* Metrics */

[data-testid="metric-container"] {
    background-color: white;
    border-radius: 15px;
    padding: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background-color: white;
    border-radius: 10px;
    padding: 10px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background-color: #5f27cd !important;
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.markdown(
    '<p class="main-header">Iris Flower Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-header">Machine Learning Classification using Random Forest</p>',
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

@st.cache_data
def load_data():

    iris = load_iris()

    X = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    y = pd.Series(iris.target)

    return X, y

X, y = load_data()

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

@st.cache_resource
def train_model():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    return model

model = train_model()

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "Prediction",
        "Visualizations",
        "Model Performance",
        "Dataset"
    ]
)

# ===================================================
# PREDICTION PAGE
# ===================================================

if page == "Prediction":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.header("Flower Prediction")

    st.write("Enter flower measurements below:")

    feature_names = {
        "sepal length (cm)": "Sepal Length",
        "sepal width (cm)": "Sepal Width",
        "petal length (cm)": "Petal Length",
        "petal width (cm)": "Petal Width"
    }

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        input_data = {}

        for i, column in enumerate(X.columns):

            label = feature_names.get(column, column)

            value = st.number_input(
                label,
                value=int(X[column].mean()),
                step=1
            )

            input_data[column] = value

        submit = st.form_submit_button(
            "Predict Flower Type"
        )

    if submit:

        input_df = pd.DataFrame([input_data])

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)

        flower_classes = {
            0: "Setosa",
            1: "Versicolor",
            2: "Virginica"
        }

        flower = flower_classes[prediction[0]]

        st.markdown("---")

        if flower == "Setosa":
            st.success(f"Predicted Flower: {flower}")

        elif flower == "Versicolor":
            st.info(f"Predicted Flower: {flower}")

        else:
            st.warning(f"Predicted Flower: {flower}")

    st.markdown('</div>', unsafe_allow_html=True)

# ===================================================
# VISUALIZATION PAGE
# ===================================================

elif page == "Visualizations":

    st.header("Flower Visualizations")

    tab1, tab2, tab3 = st.tabs([
        "Distribution Plot",
        "Correlation Heatmap",
        "Scatter Plot"
    ])

    # DISTRIBUTION

    with tab1:

        feature = st.selectbox(
            "Select Feature",
            X.columns
        )

        fig1, ax1 = plt.subplots(figsize=(10, 5))

        sns.histplot(
            X[feature],
            kde=True,
            color="#5f27cd",
            ax=ax1
        )

        st.pyplot(fig1)

    # HEATMAP

    with tab2:

        fig2, ax2 = plt.subplots(figsize=(8, 5))

        sns.heatmap(
            X.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax2
        )

        st.pyplot(fig2)

    # SCATTER

    with tab3:

        x_feature = st.selectbox(
            "Select X Axis",
            X.columns,
            key="x"
        )

        y_feature = st.selectbox(
            "Select Y Axis",
            X.columns,
            key="y"
        )

        fig3, ax3 = plt.subplots(figsize=(8, 5))

        scatter = ax3.scatter(
            X[x_feature],
            X[y_feature],
            c=y,
            cmap="viridis",
            s=100
        )

        plt.xlabel(x_feature)
        plt.ylabel(y_feature)

        st.pyplot(fig3)

# ===================================================
# MODEL PERFORMANCE
# ===================================================

elif page == "Model Performance":

    st.header("Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.2f}")

    with col2:
        st.metric("Training Samples", len(X_train))

    with col3:
        st.metric("Testing Samples", len(X_test))

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig4, ax4 = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Purples',
        ax=ax4
    )

    st.pyplot(fig4)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

# ===================================================
# DATASET PAGE
# ===================================================

elif page == "Dataset":

    st.header("Dataset Overview")

    st.subheader("Dataset Preview")

    st.dataframe(X.head())

    st.subheader("Dataset Shape")

    st.write(f"Rows: {X.shape[0]}")
    st.write(f"Columns: {X.shape[1]}")

    st.subheader("Dataset Statistics")

    st.dataframe(X.describe())

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <center>
        <h4>
            Developed using Streamlit & Random Forest Classification
        </h4>
    </center>
    """,
    unsafe_allow_html=True
)