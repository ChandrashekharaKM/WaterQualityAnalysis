import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
    ExtraTreesClassifier
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. DATA LOADING AND PREPARATION ---

print("Loading dataset...")
try:
    df = pd.read_csv('water_potability.csv')
except FileNotFoundError:
    print("Error: 'water_potability.csv' not found. Please download it from Kaggle.")
    exit()

print("Handling missing values...")
df['ph'] = df.groupby('Potability')['ph'].transform(lambda x: x.fillna(x.mean()))
df['Sulfate'] = df.groupby('Potability')['Sulfate'].transform(lambda x: x.fillna(x.mean()))
df['Trihalomethanes'] = df.groupby('Potability')['Trihalomethanes'].transform(lambda x: x.fillna(x.mean()))
print("Dataset prepared.")


# --- 2. FEATURE ENGINEERING ---

print("Performing feature engineering...")
df['ph_hardness_interaction'] = df['ph'] * df['Hardness']
df['solids_conductivity_ratio'] = df['Solids'] / (df['Conductivity'] + 1e-6)
print("New features created.")


# --- 3. DATA SPLITTING AND SCALING ---

X = df.drop('Potability', axis=1)
y = df['Potability']
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data split and scaled.")


# --- 4. DEFINE ALL 15 CLASSIFIERS ---

print("\nInitializing all 15 classifiers...")
classifiers = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Lasso Logistic (L1)": LogisticRegression(penalty='l1', solver='liblinear', random_state=42),
    "Ridge Classifier": RidgeClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Support Vector Machine": SVC(probability=True, random_state=42),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Extra Trees": ExtraTreesClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "LightGBM": LGBMClassifier(random_state=42),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42),
    "MLPClassifier (Neural Net)": MLPClassifier(max_iter=500, random_state=42)
}


# --- 5. TRAIN AND EVALUATE ALL MODELS ---

results = []
best_model_name = ""
best_accuracy = 0.0
best_model_object = None

print("Training and evaluating all models. This may take a few minutes...")

for name, clf in classifiers.items():
    print(f"  Training {name}...")
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1-Score": f1,
        "Precision": precision,
        "Recall": recall
    })
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model_name = name
        best_model_object = clf

# --- 6. DISPLAY RESULTS AND SAVE ARTIFACTS ---

results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

print("\n--- Model Comparison Results ---")
print(results_df)
print("----------------------------------")
print(f"\nBest performing model: '{best_model_name}' with {best_accuracy*100:.2f}% accuracy.")

print("\nSaving the best model ('best_model.pkl'), full results, scaler, and feature list...")
joblib.dump(best_model_object, 'best_model.pkl')
joblib.dump(results_df, 'all_model_results.pkl') # Save the full results dataframe
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(feature_names, 'feature_names.pkl')

print("\nTraining and comparison complete. All artifacts have been saved successfully.")
