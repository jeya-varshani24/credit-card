
import os
import argparse
import joblib
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except:
    HAS_XGB = False

# Optional SMOTE
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except:
    HAS_SMOTE = False



def load_data(path='data/credit_approval.csv'):
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Loaded dataset from {path}, Shape: {df.shape}")
        return df
    else:
        print("Data file not found. Creating synthetic demo dataset...")
        return synthetic_demo_dataset()


def synthetic_demo_dataset(n=1000, random_state=42):
    np.random.seed(random_state)

    age = np.random.randint(21, 70, n)
    income = np.random.normal(50000, 20000, n).clip(5000, 200000)
    emp_len = np.random.choice(['<1','1-3','3-5','5-10','10+'], n)
    credit_history = np.random.choice(['good','bad','unknown'], n, p=[0.65, 0.25, 0.1])
    loan_amt = np.random.normal(5000, 3000, n).clip(500, 50000)
    purpose = np.random.choice(['car','education','home','personal','business'], n)
    gender = np.random.choice(['M','F'], n)
    married = np.random.choice(['Y','N'], n)

    score = (income/10000) + (age/50) + (loan_amt/10000) + (np.where(credit_history=='good',1,0)*2)
    prob = 1 / (1 + np.exp(-0.5*(score-3)))
    approved = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        'Age': age,
        'Income': income,
        'EmploymentLength': emp_len,
        'CreditHistory': credit_history,
        'LoanAmount': loan_amt,
        'Purpose': purpose,
        'Gender': gender,
        'Married': married,
        'Approved': approved
    })

    print("Synthetic dataset created.")
    return df



def preprocess(df, target='Approved'):
    if target not in df.columns:
        raise ValueError(f"Target '{target}' missing in dataset")

    X = df.drop(columns=[target])
    y = df[target].astype(int)

    numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object','category']).columns.tolist()

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # FIXED HERE → sparse_output=False
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numeric_cols),
        ('cat', categorical_pipeline, categorical_cols)
    ])

    return X, y, preprocessor



def train_models(X_train, y_train, preprocessor, use_smote=False):
    models = {
        "LogisticRegression": Pipeline([
            ('pre', preprocessor),
            ('clf', LogisticRegression(max_iter=1000))
        ]),
        "RandomForest": Pipeline([
            ('pre', preprocessor),
            ('clf', RandomForestClassifier(random_state=42))
        ]),
        "GradientBoosting": Pipeline([
            ('pre', preprocessor),
            ('clf', GradientBoostingClassifier(random_state=42))
        ])
    }

    if HAS_XGB:
        models["XGBoost"] = Pipeline([
            ('pre', preprocessor),
            ('clf', XGBClassifier(eval_metric='logloss', random_state=42))
        ])

    trained = {}
    for name, pipe in models.items():
        print(f"\nTraining {name}...")

        if use_smote and HAS_SMOTE:
            X_pre = pipe.named_steps['pre'].fit_transform(X_train)
            sm = SMOTE(random_state=42)
            X_res, y_res = sm.fit_resample(X_pre, y_train)
            pipe.named_steps['clf'].fit(X_res, y_res)
        else:
            pipe.fit(X_train, y_train)

        trained[name] = pipe
        print(f"{name} trained successfully.")

    return trained



def evaluate_model(pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }

    try:
        y_proba = pipe.predict_proba(X_test)[:,1]
        metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
    except:
        pass

    return metrics



def save_model(pipe, path='models/best_model.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipe, path)
    print(f"Saved best model at: {path}")



def main(args):
    df = load_data(args.data_path)

    print("\nDataset preview:")
    print(df.head())
    print("\nMissing values:\n", df.isnull().sum())
    print("\nClass balance:\n", df['Approved'].value_counts(normalize=True))

    X, y, preprocessor = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    use_smote = args.smote and HAS_SMOTE

    trained = train_models(X_train, y_train, preprocessor, use_smote)

    results = {}
    for name, model in trained.items():
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics
        print(f"\n{name} Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    best_model = max(results.items(), key=lambda x: x[1]['f1'])[0]
    print(f"\nBest model selected: {best_model}")

    save_model(trained[best_model], args.model_path)

    print("\nTraining complete!")



APP_CODE = """
import streamlit as st
import pandas as pd
import joblib

st.title('Credit Card Approval Prediction')

model = joblib.load('models/best_model.joblib')

age = st.number_input('Age', 18, 100, 30)
income = st.number_input('Income', 1000, 500000, 50000)
emp = st.selectbox('EmploymentLength', ['<1','1-3','3-5','5-10','10+'])
ch = st.selectbox('CreditHistory', ['good','bad','unknown'])
loan = st.number_input('LoanAmount', 500, 100000, 5000)
purpose = st.selectbox('Purpose', ['car','education','home','personal','business'])
gender = st.selectbox('Gender', ['M','F'])
married = st.selectbox('Married', ['Y','N'])

df = pd.DataFrame([{
    'Age': age,
    'Income': income,
    'EmploymentLength': emp,
    'CreditHistory': ch,
    'LoanAmount': loan,
    'Purpose': purpose,
    'Gender': gender,
    'Married': married
}])

if st.button('Predict'):
    pred = model.predict(df)[0]
    st.success("APPROVED" if pred==1 else "DENIED")
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/credit_approval.csv")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--model-path", type=str, default="models/best_model.joblib")
    parser.add_argument("--app", action="store_true")

    args = parser.parse_args()

    if args.app:
        with open("credit_app_streamlit.py", "w") as f:
            f.write(APP_CODE)
        print("Streamlit app created: credit_app_streamlit.py")
        print("Run: streamlit run credit_app_streamlit.py")
    elif args.train:
        main(args)
    else:
        print("No action specified. Use --train or --app.")
