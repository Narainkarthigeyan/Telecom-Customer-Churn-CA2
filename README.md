**Telecom Churn Analytics Platform**

**Overview**
The Telecom Churn Analytics Platform is an interactive machine learning project developed to analyze customer churn behavior in the telecom industry. The platform allows users to perform exploratory data analysis, train machine learning models, visualize customer churn patterns, and generate business insights through an interactive Streamlit dashboard.

The project uses machine learning algorithms such as Logistic Regression, Random Forest, and XGBoost to predict customer churn based on customer demographic and service-related features.

**Features**
1. Interactive Dashboard
--User-friendly Streamlit interface
--Dark-themed professional UI
--Easy navigation between sections
2. Dataset Upload Support
--Uses a default telecom churn dataset
--Allows users to upload their own telecom churn dataset
--Dataset validation to ensure compatibility
3. Exploratory Data Analysis (EDA)
--The platform automatically generates charts and plots for better insights
4. Automatic Model Training
--The system automatically trains:
   Logistic Regression
   Random Forest
   XGBoost
5. Model Evaluation
--Displays: Accuracy, Precision, Recall, F1 Score, Classification Report, Confusion Matrix
6. Feature Importance Analysis
--Displays top features affecting customer churn
--Helps identify important business factors
7. Business Insights
--The platform generates insights such as:
   Customers with lower tenure are more likely to churn
   Higher monthly charges increase churn probability
   Contract type significantly affects churn
   Payment methods influence churn behavior
   
**Technologies Used**
Python, Streamlit, Pandas, NumPy, Scikit-learn, XGBoost, Seaborn, Matplotlib

**Machine Learning Models Used**
Model	Purpose
1. Logistic Regression - Baseline classification
2. Random Forest - Ensemble learning
3. XGBoost - Boosted decision tree model
   
**Project Structure**
Telecom-Churn-Analytics/
│
├── data/
│   └── preprocessed_churn_data.csv
│
├── models/
│   └── trained models
│
├── notebooks/
│   ├── preprocessing.ipynb
│   ├── eda.ipynb
│   └── model_training.ipynb
│
├── app.py
│
├── requirements.txt
│
└── README.md

**Dataset Information**
The dataset contains telecom customer information taken from Kaggle - IBM Telco customer churn dataset

**Installation**
Step 1: Clone Repository
git clone <repository_link>

Step 2: Navigate to Project Folder
cd Telecom-Churn-Analytics

Step 3: Install Required Libraries
pip install -r requirements.txt

Step 4: Running the Application
Run the Streamlit application using:
streamlit run app.py

**Model Workflow**
Dataset
   ↓
Preprocessing
   ↓
Exploratory Data Analysis
   ↓
Feature Scaling
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Business Insights

**Key Insights from the Project**
1. Customers with month-to-month contracts churn more frequently.
2. Customers with high monthly charges show higher churn probability.
3. Customers with lower tenure are more likely to leave.
4. Certain payment methods are associated with higher churn rates.
5. Contract type strongly influences customer retention.

**Future Improvements**
1. Hyperparameter tuning SMOTE for class balancing
2. Real-time prediction system
3. Advanced analytics dashboard
4. Customer retention recommendation engine
5. Model deployment on cloud platforms
   
**Conclusion**
This project demonstrates how machine learning and data analytics can be used to predict customer churn and generate valuable business insights in the telecom sector. The platform combines data visualization, automated machine learning, and interactive dashboards to create a complete end-to-end analytics solution.

THANKYOU!

--Narain Karthigeyan
