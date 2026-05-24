import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
import warnings
warnings.filterwarnings("ignore")


st.set_page_config(
    page_title="Churn Analytics Platform",
    layout="wide")
st.title("📊Telecom Churn Analytics Platform")
st.markdown(
    """
    Analyze customer churn datasets, train ML models,
    visualize insights, and compare performance.
    """
)

DEFAULT_DATASET = "data\preprocessed_churn_data.csv"

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "Home",
        "EDA Dashboard",
        "Train Model",
        "Prediction Insights"
    ]
)

uploaded_file = st.sidebar.file_uploader("Upload Telecom Churn Dataset (Optional)",type=["csv"])

# ======================================
# LOAD DATASET
# ======================================

@st.cache_data
def load_default_dataset():
    return pd.read_csv(DEFAULT_DATASET)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    #validate if uploaded dataset has all the necessary columns
    required_columns = ["Churn","tenure","MonthlyCharges","Contract","PaymentMethod"]
    missing_cols = [
        col for col in required_columns
        if col not in df.columns
    ]
    if len(missing_cols) > 0:
        st.error(
            f"""
            Invalid telecom churn dataset.

            Missing columns:
            {missing_cols}
            """
        )
        st.stop()

    st.sidebar.success("Telecom Churn Dataset Loaded Successfully"    )

else:

    df = load_default_dataset()

    st.sidebar.info(
        "Using Default Telecom Churn Dataset"
    )

#download sample dataset for reference
with open(DEFAULT_DATASET, "rb") as file:

    st.sidebar.download_button(
        label="Download Sample Dataset",
        data=file,
        file_name="sample_telecom_churn_dataset.csv",
        mime="text/csv"
    )

#preprocessing
def preprocess_data(df):

    df = df.copy()
    for col in df.columns: #impute for missing values
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0],inplace=True)
        else:
            df[col].fillna(df[col].median(),inplace=True)

    cat_cols = df.select_dtypes(include="object").columns

    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])    #encoding
    return df

#churn and no churn labels
def add_display_labels(df):
    df_display = df.copy()

    if "Churn" in df_display.columns:
        if df_display["Churn"].dtype != "object":
            df_display["Churn"] = df_display[
                "Churn"
            ].map({
                0: "No Churn",
                1: "Churn"
            })

    if "Contract" in df_display.columns:
        if df_display["Contract"].dtype != "object":
            df_display["Contract"] = df_display[
                "Contract"
            ].map({
                0: "Month-to-month",
                1: "One year",
                2: "Two year"
            })

    if "PaymentMethod" in df_display.columns:
        if df_display["PaymentMethod"].dtype != "object":
            df_display["PaymentMethod"] = df_display[
                "PaymentMethod"
            ].map({
                0: "Bank Transfer",
                1: "Credit Card",
                2: "Electronic Check",
                3: "Mailed Check"
            })

    return df_display

#homepage
if page == "Home":
    st.header("📁 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        if "Churn" in df.columns:
            churn_col = df["Churn"]

            if churn_col.dtype == "object":
                churn_rate = round((churn_col == "Yes").mean() * 100,2)

            else:
                churn_rate = round(churn_col.mean() * 100,2)

            st.metric("Churn Rate",f"{churn_rate}%")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isnull().sum()
    })

    st.dataframe(info_df)

#EDA
elif page == "EDA Dashboard":

    #plt.style.use("dark_background")
    #sns.set_style("darkgrid")

    st.header("📈 Exploratory Data Analysis")
    processed_df = preprocess_data(df)
    display_df = add_display_labels(processed_df)

    #1
    if "Churn" in display_df.columns:
        st.subheader("📌 Churn Distribution")
        fig, ax = plt.subplots(figsize=(7,4))
        sns.countplot(x="Churn",data=display_df,palette="viridis",ax=ax)
        ax.set_title("Customer Churn Distribution",fontsize=16,fontweight="bold")
        ax.set_xlabel("Churn Status")
        ax.set_ylabel("Customer Count")
        plt.tight_layout()
        st.pyplot(fig)

    #2
    if "tenure" in display_df.columns:
        st.subheader("📌 Tenure Distribution")
        fig, ax = plt.subplots(figsize=(8,4))
        sns.histplot(display_df["tenure"],bins=30,kde=True,color="cyan",ax=ax)
        ax.set_title("Customer Tenure Distribution",fontsize=16,fontweight="bold")
        ax.set_xlabel("Tenure")
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        st.pyplot(fig)

    #3
    st.subheader("📌 Monthly Charges Vs Churn")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(x="Churn",y="MonthlyCharges",data=display_df,palette="Set2",ax=ax)
    ax.set_title("Monthly Charges vs Churn")
    st.pyplot(fig)

    #4
    st.subheader("📌 Tenure Vs Churn")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(x="Churn",y="tenure",data=display_df,palette="Set3",ax=ax)
    ax.set_title("Tenure vs Churn")
    st.pyplot(fig)

    #5
    st.subheader("📌 Contract Type Vs Churn")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.countplot(x="Contract",hue="Churn",data=display_df,palette="Set2",ax=ax)
    ax.set_title("Contract Type vs Churn")
    st.pyplot(fig)

    #6
    st.subheader("📌 Payment Method Vs Churn")
    fig, ax = plt.subplots(figsize=(10,5))
    sns.countplot(x="PaymentMethod",hue="Churn",data=display_df,palette="Set2",ax=ax)
    plt.xticks(rotation=20)
    ax.set_title("Payment Method vs Churn")
    st.pyplot(fig)

    #7
    st.subheader("📌 Correlation Heatmap")
    corr = processed_df.corr()
    fig, ax = plt.subplots(figsize=(16,10))
    sns.heatmap(corr,annot=True,cmap="coolwarm",fmt=".2f",linewidths=0.5,square=False,cbar=True,annot_kws={"size":8},ax=ax)
    ax.set_title("Feature Correlation Heatmap",fontsize=18,fontweight="bold",pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    st.pyplot(fig)

#models
elif page == "Train Model":

    st.header("🤖 Automatic Model Training")
    processed_df = preprocess_data(df)
    if "Churn" not in processed_df.columns:
        st.error("Dataset must contain a 'Churn' column")
        st.stop()

    X = processed_df.drop("Churn", axis=1)
    y = processed_df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    st.info("Training Logistic Regression, Random Forest and XGBoost models automatically")

    if st.button("Start Training"):
        with st.spinner("Training models..."):

            #logistic regression
            lr_model = LogisticRegression()
            lr_model.fit(X_train, y_train)
            lr_pred = lr_model.predict(X_test)
            lr_acc = accuracy_score(y_test,lr_pred)

            #random forest
            rf_model = RandomForestClassifier(n_estimators=100,random_state=42)
            rf_model.fit(X_train, y_train)
            rf_pred = rf_model.predict(X_test)
            rf_acc = accuracy_score(y_test,rf_pred)

            #xgboost
            xgb_model = XGBClassifier(eval_metric="logloss",random_state=42)
            xgb_model.fit(X_train, y_train)
            xgb_pred = xgb_model.predict(X_test)
            xgb_prob = xgb_model.predict_proba(X_test)[:,1]
            xgb_acc = accuracy_score(y_test,xgb_pred)

            #performance scores
            precision = precision_score(y_test,xgb_pred)
            recall = recall_score(y_test,xgb_pred)
            f1 = f1_score(y_test,xgb_pred)

            st.success("Model Training Completed Successfully")

            #metrics display
            st.subheader("📊 Model Performance")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",f"{xgb_acc:.2f}")
            c2.metric("Precision",f"{precision:.2f}")
            c3.metric("Recall",f"{recall:.2f}")
            c4.metric("F1 Score",f"{f1:.2f}")

            #model comparision
            st.subheader("📈 Model Comparison")
            comparison_df = pd.DataFrame({
                "Model": [
                    "Logistic Regression",
                    "Random Forest",
                    "XGBoost"
                ],
                "Accuracy": [
                    lr_acc,
                    rf_acc,
                    xgb_acc
                ]
            })

            fig, ax = plt.subplots(figsize=(8,5))
            sns.barplot(x="Model",y="Accuracy",data=comparison_df,palette="Set2",ax=ax)
            ax.set_title("Model Comparison")
            st.pyplot(fig)

            #confusion matrix
            st.subheader("🧩 Confusion Matrix")
            cm = confusion_matrix(y_test,xgb_pred)
            fig, ax = plt.subplots(figsize=(6,4))
            sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",ax=ax)

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

            st.pyplot(fig)

            #features
            st.subheader("🔥 Top Feature Importance")
            importance_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": xgb_model.feature_importances_
            })

            importance_df = importance_df.sort_values(by="Importance",ascending=False)

            fig, ax = plt.subplots(figsize=(10,6))
            sns.barplot(x="Importance",y="Feature",data=importance_df.head(10),palette="viridis",ax=ax)
            ax.set_title("Top Feature Importance")
            st.pyplot(fig)

            #insights
            st.subheader("💡 Key Insights")
            insights = []
            top_features = importance_df.head(5)["Feature"].values

            if "tenure" in top_features:
                insights.append("Customers with lower tenure are more likely to churn.")

            if "MonthlyCharges" in top_features:
                insights.append("Higher monthly charges strongly impact churn.")

            if "Contract" in top_features:
                insights.append("Contract type significantly affects customer retention.")

            if "PaymentMethod" in top_features:
                insights.append("Payment methods influence churn patterns.")

            if len(insights) == 0:
                insights.append("Multiple factors collectively influence churn behavior.")

            for insight in insights:
                st.write("✅", insight)

            #classification report
            st.subheader("📄 Classification Report")

            report = classification_report(y_test,xgb_pred,output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose())

            #report topic explanation
            with st.expander("📘 Understand Classification Report"):
                st.markdown("""
                ### Class Labels
                - **0 → No Churn**
                - **1 → Churn**

                ### Metrics:
                #### 1. Precision
                Measures how many predicted churn customers were actually correct.

                #### 2. Recall
                Measures how many actual churn customers were successfully identified.

                #### 3. F1-Score
                Balance between precision and recall.

                #### 4. Support
                Total number of samples in each class.

                ### -- Insights --
                - The model performs better at identifying non-churn customers.
                - Churn prediction is comparatively harder due to class imbalance.
                - The model still captures important churn patterns effectively.
                """)

#insights page
elif page == "Prediction Insights":

    st.header("📌 Prediction Insights")
    st.write("""This section explains the behavior of the trained churn prediction model.""")
    st.info(
        """
        The platform automatically:
        - Detects churn patterns
        - Identifies important customer features
        - Compares ML models
        - Generates business insights
        """
    )
    st.success("Use the 'Train Model' section to generate insights automatically.")