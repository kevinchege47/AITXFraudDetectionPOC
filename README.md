# AI Fraud Detection

A comprehensive Python tutorial for building a financial fraud detection system using machine learning. This project demonstrates a complete pipeline from data generation to model evaluation, focusing on handling imbalanced datasets and optimizing for fraud detection metrics.

## Features

- **Synthetic Data Generation**: Creates realistic transaction data with configurable fraud rates
- **Exploratory Data Analysis**: Visualizes feature distributions and correlations
- **Feature Engineering**: Adds derived features like risk scores and amount tiers
- **Class Imbalance Handling**: Uses SMOTE for oversampling minority class
- **Multiple Models**: Compares Logistic Regression, Random Forest, and XGBoost
- **Comprehensive Evaluation**: Includes precision-recall curves, ROC-AUC, and confusion matrices
- **Threshold Tuning**: Demonstrates how to adjust decision thresholds for business needs

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- imbalanced-learn
- xgboost
- matplotlib
- seaborn

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/AIFraudDetection.git
   cd AIFraudDetection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the fraud detection pipeline:
```bash
python fraud-detection.py
```

The script will:
1. Generate synthetic transaction data
2. Perform exploratory data analysis and save visualizations
3. Engineer features and handle class imbalance
4. Train and evaluate multiple models
5. Generate performance plots and feature importance analysis

## Output Files

The script generates several visualization files:
- `eda_distributions.png`: Feature distributions by class
- `correlation_heatmap.png`: Feature correlation matrix
- `confusion_matrices.png`: Confusion matrices for all models
- `pr_curves.png`: Precision-recall curves
- `feature_importance.png`: XGBoost feature importances

## Key Concepts Covered

- Handling imbalanced datasets with SMOTE
- Proper train/test splitting with stratification
- Feature scaling and data leakage prevention
- Model evaluation metrics for imbalanced classification
- Threshold tuning for precision-recall trade-offs

## Next Steps

- Adapt to real datasets like the Kaggle Credit Card Fraud Detection dataset
- Implement unsupervised anomaly detection with autoencoders
- Add time-series features and rolling statistics
- Experiment with LightGBM for larger datasets

## License

This project is open source and available under the [MIT License](LICENSE).
