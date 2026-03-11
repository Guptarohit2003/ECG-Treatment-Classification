# AI-Enhanced Approaches for Personalised Cardiac Treatment: Insights from ECG Data

This repository contains the core reproducible scripts for the classical machine learning pipeline evaluation on the ECDGMMLD and ECGRDVQ datasets, as presented in the manuscript "AI-Enhanced Approaches for Personalised Cardiac Treatment: Insights from ECG Data".

## Description
The provided Python scripts execute the complete methodology:
1. **Data Preprocessing & Feature Extraction:** Structuring raw physiological signals and extracting clinical features (RR, PR, QT, QRS, HRV).
2. **Model Training & Evaluation:** Implementing and optimizing the Random Forest, XGBoost, and Support Vector Machine (SVM) models via GridSearch.
3. **External Generalizability:** Validating the trained ensemble approach against an external, independent test cohort.

## Contents
* `Ecg-eff.ipynb`: The primary pipeline for the ECGDMMLD dataset. Performs data preprocessing, feature extraction, scaling (strictly post train-test split to avoid leakage), model training, evaluation metrics, and visualization generation (Confusion Matrices, Feature Importances, ROC curves, 12-lead ECG sample).
* `process_ecgrdvq.py`: The independent validation script for streaming and processing the PhysioNet ECGRDVQ dataset, applying the identical ML pipeline to demonstrate generalizability.
* `requirements.txt`: The specific library dependencies and versions used in the computational environment.

## Usage
1. Clone the repository to your local machine.
2. Install the required dependencies: `pip install -r requirements.txt`. (Alternatively, run the notebooks directly on platforms like Google Colab or Kaggle).
3. Datasets must be retrieved independently from PhysioNet due to their usage agreements:
   - ECGDMMLD: https://physionet.org/content/ecgdmmld/1.0.0/
   - ECGRDVQ: https://physionet.org/content/ecgrdvq/1.0.0/
4. Ensure target raw/CSV files are placed in the configured directories defined in the scripts.
5. Execute the Notebook directly: `jupyter notebook Ecg-eff.ipynb`

## License
This code is provided for research reproducibility purposes aligned with the publication's Data and Code Availability declarations.
