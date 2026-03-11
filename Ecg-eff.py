# !pip install xgboost

import pandas as pd
import os
import numpy as np
import wfdb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC

from sklearn.impute import SimpleImputer
import xgboost as xgb
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

import neurokit2 as nk
from sklearn.model_selection import GridSearchCV

# Load clinical data
clinical_df = pd.read_csv("C:\\PROFO\\dataset\\ecg-effects\\SCR-003.Clinical.Data.csv")

# Display first few rows
print(clinical_df.head())

raw_ecg_path = "C:\\PROFO\\dataset\\ecg-effects\\raw/"

def load_ecg_from_subdirs(record_id, base_path):
    for subdir in range(2001, 2023):  # Iterate through subdirectories 2001 to 2022
        subdir_path = os.path.join(base_path, str(subdir))
        record_path = os.path.join(subdir_path, record_id)
        if os.path.exists(record_path + '.dat'):  # Check if the ECG file exists
            record = wfdb.rdrecord(record_path)
            return record.p_signal
    return None  # Return None if the record is not found

clinical_df['ECG_Signal'] = clinical_df['EGREFID'].apply(lambda x: load_ecg_from_subdirs(x, raw_ecg_path))

print(clinical_df[['EGREFID', 'TRTA', 'ECG_Signal']].head())

record_id = '39BF8219-C83A-4121-926F-2BC730FBE127' 
ecg_signal = load_ecg_from_subdirs(record_id,raw_ecg_path)

if ecg_signal is not None:
    plt.figure(figsize=(12, 10))

    # Plot each lead in a separate subplot
    for i in range(12):  # There are 12 leads in the ECG data
        plt.subplot(6, 2, i + 1)
        plt.plot(ecg_signal[:, i])  # Plot the i-th lead
        plt.title(f"Lead {i+1}")  # Title for each lead
        plt.xlabel('Time (samples)')  # X-axis is time
        plt.ylabel('Amplitude (µV)')  # Y-axis is amplitude

    plt.suptitle(f"ECG Signal Visualization for Record ID: {record_id}")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
else:
    print(f"ECG signal for record ID {record_id} not found.")

clinical_df.head(1)

def normalize_ecg(ecg_signal):
    if ecg_signal is not None:
        scaler = StandardScaler()
        return scaler.fit_transform(ecg_signal)
    return None

clinical_df['ECG_Signal'] = clinical_df['ECG_Signal'].apply(normalize_ecg)

ecg_signal_normalized = clinical_df['ECG_Signal'].iloc[0]
plt.figure(figsize=(12, 10))
for i in range(12):
    plt.subplot(6, 2, i+1)
    plt.plot(ecg_signal_normalized[:, i], label=f'Lead {i+1}')
    plt.title(f'Lead {i+1}')
    plt.xlabel('Sample')
    # plt.ylabel('Normalized Amplitude')
    plt.legend(loc='best')

plt.suptitle('Normalized ECG Signal Across All Leads')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Example: Extract mean amplitude from the normalized ECG signals
clinical_df['Mean_Amplitude'] = clinical_df['ECG_Signal'].apply(lambda x: np.mean(x) if x is not None else np.nan)

# Drop rows with missing ECG signals
clinical_df.dropna(subset=['ECG_Signal'], inplace=True)

clinical_df

def extract_hrv_features(ecg_signal):
    if ecg_signal is not None and len(ecg_signal) > 0:
        try:
            # Detect R-peaks
            _, rpeaks = nk.ecg_peaks(ecg_signal[:, 0], sampling_rate=1000)
            
            if len(rpeaks['ECG_R_Peaks']) > 1:  # Ensure there are R-peaks detected
                # Compute HRV features
                hrv = nk.hrv_time(rpeaks, sampling_rate=1000)
                
                # Extract relevant HRV metrics
                return hrv['HRV_MeanNN'].values[0] if 'HRV_MeanNN' in hrv.columns else np.nan
            else:
                return np.nan  # No valid R-peaks detected
        except Exception as e:
            print(f"Error processing ECG signal: {e}")
            return np.nan
    return np.nan

clinical_df['HRV_MeanNN'] = clinical_df['ECG_Signal'].apply(extract_hrv_features)

# Combine the features and treatment labels into a new DataFrame for visualization
df_visual = pd.DataFrame({
    'RR': clinical_df['RR'],
    'PR': clinical_df['PR'],
    'QT': clinical_df['QT'],
    'QRS': clinical_df['QRS'],
    'Treatment': clinical_df['ARMCD']
})

# Count of each treatment in the dataset
treatment_counts = df_visual['Treatment'].value_counts()

# Plot
plt.figure(figsize=(10, 6))
treatment_counts.plot(kind='bar', color='skyblue')
plt.title('Distribution of Treatments in the Dataset')
plt.xlabel('Treatment Type')
plt.ylabel('Number of Samples')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('treatment_distribution.png', dpi=300)
print("Saved treatment_distribution.png")


# Create a figure with subplots for each feature
plt.figure(figsize=(12, 10))

# Boxplot for RR
plt.subplot(2, 2, 1)
sns.boxplot(x='Treatment', y='RR', data=df_visual)
plt.title('RR Interval by Treatment')
plt.xticks(rotation=45)

# Boxplot for PR
plt.subplot(2, 2, 2)
sns.boxplot(x='Treatment', y='PR', data=df_visual)
plt.title('PR Interval by Treatment')
plt.xticks(rotation=45)

# Boxplot for QT
plt.subplot(2, 2, 3)
sns.boxplot(x='Treatment', y='QT', data=df_visual)
plt.title('QT Interval by Treatment')
plt.xticks(rotation=45)

# Boxplot for QRS
plt.subplot(2, 2, 4)
sns.boxplot(x='Treatment', y='QRS', data=df_visual)
plt.title('QRS Interval by Treatment')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('boxplot_ecg_features_by_treatment.png', dpi=300)
print("Saved boxplot_ecg_features_by_treatment.png")

# Violin plot for RR, PR, QT, and QRS by Treatment
plt.figure(figsize=(12, 10))

# Violin plot for RR
plt.subplot(2, 2, 1)
sns.violinplot(x='Treatment', y='RR', data=df_visual)
plt.title('RR Interval by Treatment')
plt.xticks(rotation=45)

# Violin plot for PR
plt.subplot(2, 2, 2)
sns.violinplot(x='Treatment', y='PR', data=df_visual)
plt.title('PR Interval by Treatment')
plt.xticks(rotation=45)

# Violin plot for QT
plt.subplot(2, 2, 3)
sns.violinplot(x='Treatment', y='QT', data=df_visual)
plt.title('QT Interval by Treatment')
plt.xticks(rotation=45)

# Violin plot for QRS
plt.subplot(2, 2, 4)
sns.violinplot(x='Treatment', y='QRS', data=df_visual)
plt.title('QRS Interval by Treatment')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('violinplot_ecg_features_by_treatment.png', dpi=300)
print("Saved violinplot_ecg_features_by_treatment.png")


# Correlation heatmap of selected features
corr = df_visual[['RR', 'PR', 'QT', 'QRS']].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap of ECG Features')
plt.tight_layout()
plt.savefig('correlation_heatmap_ecg_features.png', dpi=300)
print("Saved correlation_heatmap_ecg_features.png")


# Pair plot to visualize relationships between features
sns.pairplot(df_visual, hue='Treatment', diag_kind='kde')
# plt.title('Pair Plot of ECG Features by Treatment')
plt.savefig('pairplot_ecg_features_by_treatment.png', dpi=300)
print("Saved pairplot_ecg_features_by_treatment.png")

# Histogram for each feature
plt.figure(figsize=(12, 10))

# Histogram for RR
plt.subplot(2, 2, 1)
sns.histplot(df_visual['RR'], kde=True)
plt.title('Distribution of RR Intervals')

# Histogram for PR
plt.subplot(2, 2, 2)
sns.histplot(df_visual['PR'], kde=True)
plt.title('Distribution of PR Intervals')

# Histogram for QT
plt.subplot(2, 2, 3)
sns.histplot(df_visual['QT'], kde=True)
plt.title('Distribution of QT Intervals')

# Histogram for QRS
plt.subplot(2, 2, 4)
sns.histplot(df_visual['QRS'], kde=True)
plt.title('Distribution of QRS Intervals')

plt.tight_layout()
plt.savefig('histograms_ecg_features.png', dpi=300)
print("Saved histograms_ecg_features.png")


# Features for training
features = clinical_df[['RR', 'PR', 'QT', 'QRS', 'JTPEAK', 'TPEAKTEND', 
                        'ERD_30', 'LRD_30', 
                        'Twave_amplitude', 'Twave_asymmetry', 'Twave_flatness', 
                        'Mean_Amplitude','HRV_MeanNN']]

# Target variable
target = clinical_df['ARMCD']

le = LabelEncoder()

# Encode categorical target
target_encoded = le.fit_transform(target)

X_train, X_test, y_train, y_test = train_test_split(features, target_encoded, 
                                                    test_size=0.2, random_state=42)

# Impute missing values and fix data leakage (Reviewer 1 Comment 3)
imputer = SimpleImputer(strategy='mean')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert back to DataFrame to preserve feature names for importance metrics
X_train = pd.DataFrame(X_train, columns=features.columns)
X_test = pd.DataFrame(X_test, columns=features.columns)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Predictions and evaluation
y_pred_rf = rf_model.predict(X_test)
df = pd.DataFrame({'y_test': y_test, 'y_pred': y_pred_rf})

print(df)

print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))

cv_scores_rf = cross_val_score(rf_model, X_train, y_train, cv=5)
print("RandomForest Cross-Validation Mean Accuracy:", cv_scores_rf.mean())
print("RandomForest Cross-Validation Standard Deviation:", cv_scores_rf.std())

# Train an SVM model
svm_model = SVC(kernel='rbf', probability=True, random_state=42)
svm_model.fit(X_train, y_train)

# Evaluate SVM on the test set
y_pred_svm = svm_model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("SVM Classification Report:\n", classification_report(y_test, y_pred_svm))

# Cross-validation for SVM
cv_scores_svm = cross_val_score(svm_model, X_train, y_train, cv=5)
print("SVM Cross-Validation Mean Accuracy:", cv_scores_svm.mean())
print("SVM Cross-Validation Standard Deviation:", cv_scores_svm.std())

# Train an XGBoost model
xgb_model = xgb.XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)

# Evaluate XGBoost on the test set
y_pred_xgb = xgb_model.predict(X_test)
print("XGBoost Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("XGBoost Classification Report:\n", classification_report(y_test, y_pred_xgb))

# Cross-validation for XGBoost
cv_scores_xgb = cross_val_score(xgb_model, X_train, y_train, cv=5)
print("XGBoost Cross-Validation Mean Accuracy:", cv_scores_xgb.mean())
print("XGBoost Cross-Validation Standard Deviation:", cv_scores_xgb.std())

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, 
                           cv=5, n_jobs=-1, verbose=2)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

y_pred_cv = best_rf.predict(X_test)
print("Best RF Model Accuracy:", accuracy_score(y_test, y_pred_cv))
print("Classification Report:\n", classification_report(y_test, y_pred_cv))


# Visualising Feature Importance Comparison: Random Forest vs. XGBoost
importances_rf = rf_model.feature_importances_
importances_xgb = xgb_model.feature_importances_
importances_best_rf = best_rf.feature_importances_

features_list = features.columns
indices_rf = importances_rf.argsort()[::-1]
indices_xgb = importances_xgb.argsort()[::-1]
indices_best_rf = importances_best_rf.argsort()[::-1]

# Create a DataFrame for better visualization
importance_df = pd.DataFrame({'Feature': features_list, 'Random Forest Importance': importances_rf, 'XGB Importance': importances_xgb, 'GridSearch Importance': importances_best_rf})
# importance_df = importance_df.sort_values(by='Feature', ascending=False)
importance_df = importance_df.set_index('Feature')
print("Feature Importance:\n", importance_df)


plt.figure(figsize=(12,8))
sns.heatmap(
    importance_df.T,
    annot=True,
    cmap='YlGnBu',
    cbar=False,
    fmt='.2f'
)
plt.title('Feature Importance Heatmap Across Models', fontsize=12)
plt.xticks(rotation=45, fontsize=12)
plt.yticks(rotation=90, fontsize=12)
plt.ylabel('Model', fontsize=12)
plt.xlabel('Features',fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance_heatmap.png', dpi=300)
print("Saved feature_importance_heatmap.png")

# Binarize the output labels for ROC curve plotting
y_test_bin = label_binarize(y_test, classes=range(10))

# Plot ROC curve for Random Forest
y_proba_rf = rf_model.predict_proba(X_test)
fpr_rf, tpr_rf, _ = roc_curve(y_test_bin.ravel(), y_proba_rf.ravel())

# Plot ROC curve for SVM
y_proba_svm = svm_model.predict_proba(X_test)
fpr_svm, tpr_svm, _ = roc_curve(y_test_bin.ravel(), y_proba_svm.ravel())

# Plot ROC curve for XGBoost
y_proba_xgb = xgb_model.predict_proba(X_test)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test_bin.ravel(), y_proba_xgb.ravel())

# Plot ROC curve for Best Random Forest
y_proba_best_rf = best_rf.predict_proba(X_test)
fpr_best_rf, tpr_best_rf, _ = roc_curve(y_test_bin.ravel(), y_proba_best_rf.ravel())

plt.figure(figsize=(10, 6))
plt.plot(fpr_rf, tpr_rf, label='Random Forest')
plt.plot(fpr_svm, tpr_svm, label='SVM')
plt.plot(fpr_xgb, tpr_xgb, label='XGBoost')
plt.plot(fpr_best_rf, tpr_best_rf, label='Best Random Forest (GridSearch)')
plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('Standardized ROC Curves for Treatment Models', fontsize=16)
plt.legend(loc="lower right", fontsize=12)
plt.tight_layout()
plt.savefig('roc_curves_standardized.png', dpi=300)
print("Saved roc_curves_standardized.png")

# Visualize ECG signals for each model's predictions
def plot_ecg_signals_for_model(model_name, y_pred_model):
    fig, axes = plt.subplots(6, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Plot each lead on a separate subplot
    for i in range(12):
        axes[i].plot(clinical_df['ECG_Signal'].iloc[0][:, i], color='darkblue', linewidth=0.8)
        axes[i].set_title(f"Lead {i+1}", fontsize=12)
        axes[i].set_xlabel('Sample', fontsize=10)
        axes[i].set_ylabel('Amplitude', fontsize=10)
        axes[i].grid(True, linestyle='--', alpha=0.6)

    plt.suptitle(f"12-Lead ECG Segment (Predicted by {model_name}: {le.inverse_transform([y_pred_model[0]])[0]})", fontsize=18, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = f"12_lead_{model_name.replace(' ', '_').replace('(', '').replace(')', '')}.png"
    plt.savefig(filename, dpi=300)
    print(f"Saved {filename}")

# Random Forest Predictions
plot_ecg_signals_for_model("Random Forest", y_pred_rf)

# SVM Predictions
plot_ecg_signals_for_model("SVM", y_pred_svm)

# XGBoost Predictions
plot_ecg_signals_for_model("XGBoost", y_pred_xgb)

# XGBoost Predictions
plot_ecg_signals_for_model("Best Random Forest (GridSearch)", y_pred_cv)

conf_matrix = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=le.classes_)

fig, ax = plt.subplots(figsize=(10, 7)) 
disp.plot(cmap='Blues',colorbar=False, ax=ax, xticks_rotation=45, text_kw={'fontsize': 14})

ax.set_xlabel('Predicted Labels', fontsize=14)
ax.set_ylabel('True Labels', fontsize=14)
ax.tick_params(axis='both', labelsize=12)
plt.title('Random Forest Confusion Matrix', fontsize=16)
plt.tight_layout()
plt.savefig('rf_confusion_matrix_standardized.png', dpi=300)
print("Saved rf_confusion_matrix_standardized.png")

plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='.2f', cmap='coolwarm', xticklabels=True)
plt.title('Random Forest Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('rf_heatmap_standardized.png', dpi=300)
print("Saved rf_heatmap_standardized.png")

# Confusion matrix for SVM
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_svm, display_labels=le.classes_)
fig, ax = plt.subplots(figsize=(10, 7))  # Adjust figure size as needed
disp.plot(cmap='Blues', ax=ax,colorbar=False, xticks_rotation=45, text_kw={'fontsize': 14})

ax.set_xlabel('Predicted Labels', fontsize=14)
ax.set_ylabel('True Labels', fontsize=14)

ax.tick_params(axis='both', labelsize=12)

plt.title('SVM Confusion Matrix', fontsize=16)
plt.tight_layout()
plt.savefig('svm_confusion_matrix_standardized.png', dpi=300)
print("Saved svm_confusion_matrix_standardized.png")

plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix_svm, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Support Vector Machine Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('svm_heatmap_standardized.png', dpi=300)
print("Saved svm_heatmap_standardized.png")

conf_matrix_xgb = confusion_matrix(y_test, y_pred_xgb)
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_xgb, display_labels=le.classes_)

fig, ax = plt.subplots(figsize=(10, 7))
disp.plot(cmap='Blues',colorbar=False, ax=ax, xticks_rotation=45,text_kw={'fontsize': 14})

ax.set_xlabel('Predicted Labels', fontsize=14)
ax.set_ylabel('True Labels', fontsize=14)

ax.tick_params(axis='both', labelsize=12)

plt.title('XGBoost Confusion Matrix',fontsize=16)
plt.tight_layout()
plt.savefig('xgboost_confusion_matrix_standardized.png', dpi=300)
print("Saved xgboost_confusion_matrix_standardized.png")

plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix_xgb, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('XG Boost Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('xgboost_heatmap_standardized.png', dpi=300)
print("Saved xgboost_heatmap_standardized.png")

conf_matrix_best_rf = confusion_matrix(y_test, y_pred_cv)
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix_best_rf, display_labels=le.classes_)
fig, ax = plt.subplots(figsize=(10, 7))  # Adjust figure size as needed
disp.plot(cmap='Blues',colorbar=False, ax=ax, xticks_rotation=45, text_kw={'fontsize': 14})

ax.set_xlabel('Predicted Labels', fontsize=14)
ax.set_ylabel('True Labels', fontsize=14)

ax.tick_params(axis='both', labelsize=12)

plt.title('Best Random Forest Confusion Matrix',fontsize=16)
plt.tight_layout()
plt.savefig('best_rf_confusion_matrix_standardized.png', dpi=300)
print("Saved best_rf_confusion_matrix_standardized.png")

plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix_best_rf, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Best Random Forest Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

