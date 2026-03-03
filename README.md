# Student Performance Prediction System

## Overview
This project implements an AI-driven solution to predict student final grades (G3) based on their study habits, attendance, and previous academic performance. The system uses Multiple Linear Regression and Decision Tree Regressor models to provide accurate predictions.

## Problem Statement
Predicting student academic performance is crucial for early intervention and support. This system helps educators identify students who may need additional assistance and understand which factors most significantly impact final grades.

## Features
- Comprehensive data exploration and preprocessing
- Two machine learning models: Linear Regression and Decision Tree
- Model comparison and evaluation using MAE, RMSE, and R² metrics
- Interactive CLI for real-time predictions
- Batch prediction capability from CSV files
- Visualization of data distributions, correlations, and model performance
- Feature importance analysis

## Dataset
- **Source**: Student Performance Dataset (Mathematics)
- **Records**: 395 students
- **Features Used**:
  - `studytime`: Weekly study time (1-4 scale)
  - `absences`: Number of school absences (0-93)
  - `G1`: First period grade (0-20)
  - `G2`: Second period grade (0-20)
- **Target**: `G3` - Final grade (0-20)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone or download this repository
2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Models
Run the main pipeline to train models and generate visualizations:
```bash
python "STUDENT PERFORMANCE PREDICTION PIPELINE.py"
```

This will:
- Perform data exploration and analysis
- Train Linear Regression and Decision Tree models
- Generate visualizations in the `figures/` directory
- Save trained models in the `models/` directory

### 2. Use the CLI Interface
Launch the interactive command-line interface:
```bash
python student_predictor_cli.py
```

#### CLI Features:
- **Option 1**: Predict using Linear Regression
- **Option 2**: Predict using Decision Tree
- **Option 3**: Compare predictions from both models
- **Option 4**: Batch prediction from CSV file
- **Option 5**: View feature information
- **Option 6**: Exit

#### Example Usage:
```
Enter your choice (1-6): 3
Enter Student Information:
Study Time (1-4): 3
Number of Absences (0-93): 5
First Period Grade - G1 (0-20): 14
Second Period Grade - G2 (0-20): 15

MODEL COMPARISON
Model                          Prediction
--------------------------------------------------
Linear Regression                    15.23/20
Decision Tree                        15.50/20
Average                              15.37/20
```

### 3. Batch Predictions
Create a CSV file with columns: `studytime`, `absences`, `G1`, `G2`

Example (`test_students.csv`):
```csv
studytime,absences,G1,G2
3,5,14,15
2,10,8,9
4,2,18,19
```

Run batch prediction through the CLI (Option 4) or programmatically.

## Project Structure
```
AI Assignment/
├── Data/
│   └── student-mat.csv                    # Dataset
├── figures/                                # Generated visualizations
│   ├── correlation_matrix.png
│   ├── data_exploration.png
│   ├── outlier_boxplots.png
│   ├── lr_actual_vs_predicted.png
│   ├── dt_actual_vs_predicted.png
│   ├── residual_plots.png
│   └── dt_feature_importance.png
├── models/                                 # Trained models
│   ├── linear_regression_model.pkl
│   └── decision_tree_model.pkl
├── STUDENT PERFORMANCE PREDICTION PIPELINE.py  # Main training script
├── student_predictor_cli.py               # CLI interface
├── requirements.txt                       # Dependencies
└── README.md                              # This file
```

## Model Performance

### Linear Regression
- MAE: 1.31
- RMSE: 2.04
- R² Score: 0.80

### Decision Tree Regressor
- MAE: 1.15
- RMSE: 1.79
- R² Score: 0.84

**Best Model**: Decision Tree Regressor (higher R² score and lower error metrics)

## Key Findings
1. **Strong Predictors**: G1 and G2 (previous grades) are the strongest predictors of final performance
2. **Study Time Impact**: Positive correlation with final grades
3. **Absences Effect**: Negative correlation with academic performance
4. **Model Accuracy**: Both models achieve >79% accuracy in predicting final grades

## Visualizations
The system generates several visualizations:
- Data distribution plots
- Correlation heatmap
- Outlier detection boxplots
- Actual vs Predicted scatter plots
- Residual analysis plots
- Feature importance chart

## Future Improvements
- Add more features (family background, social factors)
- Implement ensemble methods (Random Forest, Gradient Boosting)
- Add cross-validation for more robust evaluation
- Develop a web-based GUI interface
- Include confidence intervals for predictions
- Add model explainability (SHAP values)

## Dependencies
- numpy >= 1.24.0
- pandas >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- scikit-learn >= 1.3.0
- colorama >= 0.4.6

## License
This project is for educational purposes.

## Author
Created as part of AI coursework assignment.

## References
- Dataset: UCI Machine Learning Repository - Student Performance Dataset
- Scikit-learn Documentation: https://scikit-learn.org/
- Pandas Documentation: https://pandas.pydata.org/
