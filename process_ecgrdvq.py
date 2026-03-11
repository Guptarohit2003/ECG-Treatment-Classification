import wfdb
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

print("Loading ECGRDVQ clinical dataset...")
data_path = "C:\\PROFO\\ML project\\New folder\\ecgrdvq_clinical.csv"
clinical_df = pd.read_csv(data_path)

# Drop rows with NA in 'EXTRT' which defines the drug treatment
clinical_df = clinical_df.dropna(subset=['EXTRT'])

# For demonstration, subset to the first 50 records to speed up web-streaming processing
clinical_df = clinical_df.iloc[:50]

print("Fetching raw ECG signals directly from PhysioNet...")
def fetch_ecg_signal(record_id):
    try:
        # Stream directly from PhysioNet without downloading files to disk
        record = wfdb.rdrecord(record_id, pn_dir='ecgrdvq/1.0.0/')
        return record.p_signal
    except Exception as e:
        print(f"Failed fetching {record_id}: {e}")
        return None

# clinical_df['ECG_Signal'] = clinical_df['EGREFID'].apply(fetch_ecg_signal)
# clinical_df.dropna(subset=['ECG_Signal'], inplace=True)

# Define feature extraction
features = ['RR', 'PR', 'QT', 'QRS', 'JTPEAK', 'TPEAKTEND', 'Twave_amplitude', 'Twave_asymmetry', 'Twave_flatness']
# Note: ECGRDVQ already has these features extracted in the clinical CSV!
print("Extracting features from clinical data...")
X = clinical_df[features]

y = clinical_df['EXTRT']
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"Classes found: {le.classes_}")

# Splits
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Impute and Scale
imputer = SimpleImputer(strategy='mean')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

print("Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_preds = rf_model.predict(X_test_scaled)
print("RF Accuracy:", accuracy_score(y_test, rf_preds))

print("Training XGBoost...")
xgb_model = xgb.XGBClassifier(random_state=42)
xgb_model.fit(X_train_scaled, y_train)
xgb_preds = xgb_model.predict(X_test_scaled)
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_preds))

print("Training SVM...")
svm_model = SVC(kernel='rbf', probability=True, random_state=42)
svm_model.fit(X_train_scaled, y_train)
svm_preds = svm_model.predict(X_test_scaled)
print("SVM Accuracy:", accuracy_score(y_test, svm_preds))

print("ECGRDVQ Processing Complete.")
