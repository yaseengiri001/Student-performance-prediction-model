# ==========================================
# STUDENT PERFORMANCE PREDICTION SYSTEM
# Using Decision Tree Regressor
# ==========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create folders for outputs
os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("="*70)
print(" STUDENT PERFORMANCE PREDICTION USING DECISION TREE REGRESSOR")
print("="*70)

# ==========================================
# CHAPTER 3.1: DATASET AND PREPROCESSING
# ==========================================

print("\n" + "="*70)
print(" 3.1 DATASET AND PREPROCESSING")
print("="*70)

# Load dataset
df = pd.read_csv("Data/student-mat.csv")

print("\n--- Dataset Information ---")
print(f"Dataset Name: Student Performance Dataset (Mathematics)")
print(f"Source: UCI Machine Learning Repository")
print(f"Total Records: {df.shape[0]}")
print(f"Total Features: {df.shape[1]}")
print(f"\nFirst 5 records:")
print(df.head())

# Data types analysis
print(f"\n--- Data Types Distribution ---")
print(df.dtypes.value_counts())

# Missing values analysis
print("\n--- Missing Values Analysis ---")
missing_values = df.isnull().sum()
if missing_values.sum() == 0:
    print("Result: No missing values detected in the dataset.")
    print("Conclusion: Dataset is clean and ready for analysis.")
else:
    print("Missing values found:")
    print(missing_values[missing_values > 0])

# Statistical summary
print("\n--- Statistical Summary of Numerical Features ---")
numerical_summary = df.describe()
print(numerical_summary)

# Target variable analysis
print("\n--- Target Variable (G3 - Final Grade) Analysis ---")
print(f"Mean: {df['G3'].mean():.2f}")
print(f"Median: {df['G3'].median():.2f}")
print(f"Standard Deviation: {df['G3'].std():.2f}")
print(f"Minimum: {df['G3'].min()}")
print(f"Maximum: {df['G3'].max()}")
print(f"Range: {df['G3'].max() - df['G3'].min()}")

# Distribution visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# G3 Distribution
axes[0, 0].hist(df['G3'], bins=21, edgecolor='black', color='skyblue', alpha=0.7)
axes[0, 0].axvline(df['G3'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["G3"].mean():.2f}')
axes[0, 0].set_title('Distribution of Final Grades (G3)', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Final Grade (0-20)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Study Time Distribution
axes[0, 1].hist(df['studytime'], bins=4, edgecolor='black', color='lightgreen', alpha=0.7)
axes[0, 1].set_title('Distribution of Study Time', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Study Time (1-4 scale)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].grid(alpha=0.3)

# Absences Distribution
axes[0, 2].hist(df['absences'], bins=20, edgecolor='black', color='salmon', alpha=0.7)
axes[0, 2].set_title('Distribution of Absences', fontsize=12, fontweight='bold')
axes[0, 2].set_xlabel('Number of Absences')
axes[0, 2].set_ylabel('Frequency')
axes[0, 2].grid(alpha=0.3)

# G1 vs G3 Scatter
axes[1, 0].scatter(df['G1'], df['G3'], alpha=0.5, color='purple', s=30)
axes[1, 0].set_title('First Period Grade vs Final Grade', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('G1 (First Period Grade)')
axes[1, 0].set_ylabel('G3 (Final Grade)')
axes[1, 0].grid(alpha=0.3)

# G2 vs G3 Scatter
axes[1, 1].scatter(df['G2'], df['G3'], alpha=0.5, color='orange', s=30)
axes[1, 1].set_title('Second Period Grade vs Final Grade', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('G2 (Second Period Grade)')
axes[1, 1].set_ylabel('G3 (Final Grade)')
axes[1, 1].grid(alpha=0.3)

# Study Time vs G3 Box Plot
axes[1, 2].boxplot([df[df['studytime']==i]['G3'].values for i in range(1,5)],
                    tick_labels=['1', '2', '3', '4'])
axes[1, 2].set_title('Study Time Impact on Final Grade', fontsize=12, fontweight='bold')
axes[1, 2].set_xlabel('Study Time Level')
axes[1, 2].set_ylabel('Final Grade (G3)')
axes[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/Figure_1_Data_Exploration.png", dpi=300, bbox_inches='tight')
print("\n[SAVED] Figure 1: Data Exploration and Distribution Analysis")
plt.close()

# Outlier detection using IQR method
print("\n--- Outlier Detection (IQR Method) ---")
numerical_cols = ['studytime', 'absences', 'G1', 'G2', 'G3']
outlier_summary = []

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outlier_count = len(outliers)
    outlier_summary.append({
        'Feature': col,
        'Q1': Q1,
        'Q3': Q3,
        'IQR': IQR,
        'Lower Bound': lower_bound,
        'Upper Bound': upper_bound,
        'Outliers': outlier_count
    })
    print(f"{col}: {outlier_count} outliers detected (Lower: {lower_bound:.2f}, Upper: {upper_bound:.2f})")

# Box plots for outlier visualization
fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for idx, col in enumerate(numerical_cols):
    axes[idx].boxplot(df[col], vert=True)
    axes[idx].set_title(col, fontweight='bold')
    axes[idx].set_ylabel('Value')
    axes[idx].grid(alpha=0.3)
plt.suptitle('Figure 2: Outlier Detection Using Box Plots', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/Figure_2_Outlier_Detection.png", dpi=300, bbox_inches='tight')
print("\n[SAVED] Figure 2: Outlier Detection Using Box Plots")
plt.close()

# Feature selection
print("\n--- Feature Selection ---")
features = ['studytime', 'absences', 'G1', 'G2']
target = 'G3'

print(f"\nSelected Features: {features}")
print(f"Target Variable: {target}")

print("\nFeature Selection Justification:")
print("1. studytime: Weekly study time directly impacts learning and retention")
print("2. absences: Attendance correlates with engagement and knowledge acquisition")
print("3. G1: First period grade indicates baseline academic performance")
print("4. G2: Second period grade shows recent academic trajectory")

df_selected = df[features + [target]].copy()

# Correlation analysis
print("\n--- Correlation Analysis ---")
correlation_matrix = df_selected.corr()
print(correlation_matrix)

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="RdYlGn", fmt='.3f',
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Figure 3: Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("figures/Figure_3_Correlation_Matrix.png", dpi=300, bbox_inches='tight')
print("\n[SAVED] Figure 3: Feature Correlation Matrix")
plt.close()

print("\nKey Correlations with Target (G3):")
target_corr = correlation_matrix[target].sort_values(ascending=False)
for feature, corr_value in target_corr.items():
    if feature != target:
        print(f"  {feature}: {corr_value:.3f}")

# Data splitting
print("\n--- Data Splitting ---")
X = df_selected[features]
y = df_selected[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training Set: {X_train.shape[0]} samples ({(X_train.shape[0]/len(X))*100:.1f}%)")
print(f"Testing Set: {X_test.shape[0]} samples ({(X_test.shape[0]/len(X))*100:.1f}%)")
print(f"Features: {X_train.shape[1]}")

# ==========================================
# CHAPTER 3.2: ALGORITHM EXPLANATION
# ==========================================

print("\n" + "="*70)
print(" 3.2 DECISION TREE REGRESSOR - ALGORITHM EXPLANATION")
print("="*70)

print("""
ALGORITHM: Decision Tree Regressor

INTUITION:
A Decision Tree is a supervised learning algorithm that makes predictions by
learning simple decision rules from the training data. For regression tasks,
it predicts continuous values by recursively splitting the data into subsets
based on feature values that minimize prediction error.

HOW IT WORKS:
1. Start with all training data at the root node
2. Find the best feature and split point that minimizes variance
3. Split the data into two child nodes based on this criterion
4. Repeat steps 2-3 recursively for each child node
5. Stop when a stopping criterion is met (max depth, min samples, etc.)
6. Assign the mean value of samples in each leaf node as the prediction

MATHEMATICAL FOUNDATION:
- Splitting Criterion: Minimize Mean Squared Error (MSE)
- MSE = (1/n) * Sum(y_actual - y_predicted)^2
- At each split, choose feature and threshold that minimize weighted MSE

ADVANTAGES FOR THIS PROBLEM:
1. Non-linear relationships: Can capture complex patterns between grades
2. Feature interactions: Automatically detects how features work together
3. Interpretability: Easy to visualize and explain decisions
4. No feature scaling needed: Works with raw data
5. Handles mixed data types: Numerical features work naturally

LIMITATIONS:
1. Overfitting: Can memorize training data if not properly tuned
2. Instability: Small data changes can create different trees
3. Bias toward features with more levels

WHY DECISION TREE OVER LINEAR REGRESSION:
- Student performance is non-linear (e.g., G1=10 and G2=15 vs G1=15 and G2=10)
- Interactions matter (study time impact varies with attendance)
- No assumption of linear relationships required
- Better handles outliers and non-normal distributions
""")

# ==========================================
# CHAPTER 3.3: MODEL TRAINING AND HYPERPARAMETER TUNING
# ==========================================

print("\n" + "="*70)
print(" 3.3 MODEL TRAINING AND HYPERPARAMETER TUNING")
print("="*70)

print("\n--- Key Hyperparameters for Decision Tree ---")
print("""
1. max_depth: Maximum depth of the tree
   - Controls model complexity
   - Deeper trees can overfit

2. min_samples_split: Minimum samples required to split a node
   - Higher values prevent overfitting
   - Lower values allow more detailed splits

3. min_samples_leaf: Minimum samples required in a leaf node
   - Ensures each prediction is based on sufficient data

4. max_features: Number of features to consider for best split
   - Can reduce overfitting and training time
""")

print("\n--- Hyperparameter Tuning Using GridSearchCV ---")
print("Method: Exhaustive search with 5-fold cross-validation")

param_grid = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4]
}

print(f"\nParameter Grid:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")

print(f"\nTotal combinations to test: {np.prod([len(v) for v in param_grid.values()])}")

grid_search = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

print("\n[TRAINING] Running GridSearchCV...")
grid_search.fit(X_train, y_train)

print("\n--- Best Hyperparameters Found ---")
best_params = grid_search.best_params_
for param, value in best_params.items():
    print(f"  {param}: {value}")

print(f"\nBest Cross-Validation R² Score: {grid_search.best_score_:.4f}")

# Train final model with best parameters
best_model = grid_search.best_estimator_

print("\n--- Cross-Validation Performance ---")
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='r2')
print(f"5-Fold CV R² Scores: {cv_scores}")
print(f"Mean CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# ==========================================
# CHAPTER 4: RESULTS AND EVALUATION
# ==========================================

print("\n" + "="*70)
print(" CHAPTER 4: RESULTS AND EVALUATION")
print("="*70)

# Make predictions
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# Calculate metrics
print("\n--- 4.1 Evaluation Metrics ---")
print("""
METRICS EXPLANATION:
1. Mean Absolute Error (MAE): Average absolute difference between predictions and actual values
   - Lower is better, measured in same units as target (grade points)

2. Root Mean Squared Error (RMSE): Square root of average squared errors
   - Penalizes larger errors more than MAE
   - Lower is better

3. R² Score (Coefficient of Determination): Proportion of variance explained
   - Range: 0 to 1 (higher is better)
   - R² = 1 means perfect predictions
   - R² = 0 means model is no better than predicting the mean
""")

# Training metrics
mae_train = mean_absolute_error(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
r2_train = r2_score(y_train, y_train_pred)

# Testing metrics
mae_test = mean_absolute_error(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
r2_test = r2_score(y_test, y_test_pred)

print("\n--- 4.2 Model Performance Results ---")
print("\nTable 1: Model Performance on Training and Testing Sets")
print("-" * 60)
print(f"{'Metric':<25} {'Training Set':>15} {'Testing Set':>15}")
print("-" * 60)
print(f"{'Mean Absolute Error':<25} {mae_train:>15.4f} {mae_test:>15.4f}")
print(f"{'Root Mean Squared Error':<25} {rmse_train:>15.4f} {rmse_test:>15.4f}")
print(f"{'R² Score':<25} {r2_train:>15.4f} {r2_test:>15.4f}")
print("-" * 60)

print(f"\nInterpretation:")
print(f"- The model explains {r2_test*100:.2f}% of variance in final grades")
print(f"- Average prediction error: {mae_test:.2f} grade points (out of 20)")
print(f"- Training vs Testing R2: {r2_train:.4f} vs {r2_test:.4f}")
if r2_train - r2_test < 0.1:
    print("  > Good generalization, minimal overfitting")
else:
    print("  > Some overfitting detected")

# ==========================================
# 4.3 VISUALIZATIONS
# ==========================================

print("\n--- 4.3 Result Visualizations ---")

# Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training set
axes[0].scatter(y_train, y_train_pred, alpha=0.6, s=50, color='blue', edgecolors='black', linewidth=0.5)
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()],
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Final Grade (G3)', fontsize=11)
axes[0].set_ylabel('Predicted Final Grade', fontsize=11)
axes[0].set_title(f'Training Set\nR² = {r2_train:.4f}, MAE = {mae_train:.2f}',
                  fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Testing set
axes[1].scatter(y_test, y_test_pred, alpha=0.6, s=50, color='green', edgecolors='black', linewidth=0.5)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Final Grade (G3)', fontsize=11)
axes[1].set_ylabel('Predicted Final Grade', fontsize=11)
axes[1].set_title(f'Testing Set\nR² = {r2_test:.4f}, MAE = {mae_test:.2f}',
                  fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle('Figure 4: Actual vs Predicted Final Grades', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("figures/Figure_4_Actual_vs_Predicted.png", dpi=300, bbox_inches='tight')
print("[SAVED] Figure 4: Actual vs Predicted Final Grades")
plt.close()

# Residual Analysis
residuals_train = y_train - y_train_pred
residuals_test = y_test - y_test_pred

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Training residuals scatter
axes[0, 0].scatter(y_train_pred, residuals_train, alpha=0.6, s=40, color='blue', edgecolors='black', linewidth=0.5)
axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 0].set_xlabel('Predicted Values', fontsize=11)
axes[0, 0].set_ylabel('Residuals', fontsize=11)
axes[0, 0].set_title('Training Set: Residual Plot', fontsize=12, fontweight='bold')
axes[0, 0].grid(alpha=0.3)

# Testing residuals scatter
axes[0, 1].scatter(y_test_pred, residuals_test, alpha=0.6, s=40, color='green', edgecolors='black', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Predicted Values', fontsize=11)
axes[0, 1].set_ylabel('Residuals', fontsize=11)
axes[0, 1].set_title('Testing Set: Residual Plot', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Training residuals histogram
axes[1, 0].hist(residuals_train, bins=30, edgecolor='black', color='blue', alpha=0.7)
axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Residuals', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Training Set: Residual Distribution', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3)

# Testing residuals histogram
axes[1, 1].hist(residuals_test, bins=20, edgecolor='black', color='green', alpha=0.7)
axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Residuals', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Testing Set: Residual Distribution', fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.suptitle('Figure 5: Residual Analysis', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig("figures/Figure_5_Residual_Analysis.png", dpi=300, bbox_inches='tight')
print("[SAVED] Figure 5: Residual Analysis")
plt.close()

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n--- Feature Importance Analysis ---")
print("\nTable 2: Feature Importance Scores")
print("-" * 40)
for idx, row in feature_importance.iterrows():
    print(f"{row['Feature']:<15} {row['Importance']:>10.4f} ({row['Importance']*100:>6.2f}%)")
print("-" * 40)

plt.figure(figsize=(10, 6))
bars = plt.bar(feature_importance['Feature'], feature_importance['Importance'],
               color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'],
               edgecolor='black', linewidth=1.5)
plt.title('Figure 6: Feature Importance in Decision Tree Model',
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Features', fontsize=12)
plt.ylabel('Importance Score', fontsize=12)
plt.ylim(0, max(feature_importance['Importance']) * 1.1)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("figures/Figure_6_Feature_Importance.png", dpi=300, bbox_inches='tight')
print("[SAVED] Figure 6: Feature Importance")
plt.close()

# Decision Tree Visualization
plt.figure(figsize=(20, 12))
plot_tree(best_model,
          feature_names=features,
          filled=True,
          rounded=True,
          fontsize=10,
          max_depth=3)  # Show only first 3 levels for clarity
plt.title('Figure 7: Decision Tree Structure (First 3 Levels)',
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("figures/Figure_7_Decision_Tree_Structure.png", dpi=300, bbox_inches='tight')
print("[SAVED] Figure 7: Decision Tree Structure")
plt.close()

# ==========================================
# MODEL SAVING
# ==========================================

print("\n--- Saving Trained Model ---")
with open('models/decision_tree_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save model metadata
model_metadata = {
    'best_params': best_params,
    'features': features,
    'target': target,
    'train_size': len(X_train),
    'test_size': len(X_test),
    'mae_test': mae_test,
    'rmse_test': rmse_test,
    'r2_test': r2_test,
    'feature_importance': dict(zip(features, best_model.feature_importances_))
}

with open('models/model_metadata.pkl', 'wb') as f:
    pickle.dump(model_metadata, f)

print("[SUCCESS] Model saved to 'models/decision_tree_model.pkl'")
print("[SUCCESS] Metadata saved to 'models/model_metadata.pkl'")

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "="*70)
print(" FINAL SUMMARY")
print("="*70)

print(f"""
MODEL: Decision Tree Regressor
DATASET: Student Performance (Mathematics) - 395 records
FEATURES: {', '.join(features)}
TARGET: Final Grade (G3)

BEST HYPERPARAMETERS:
  - max_depth: {best_params['max_depth']}
  - min_samples_split: {best_params['min_samples_split']}
  - min_samples_leaf: {best_params['min_samples_leaf']}

PERFORMANCE METRICS (Testing Set):
  - R² Score: {r2_test:.4f} ({r2_test*100:.2f}% variance explained)
  - Mean Absolute Error: {mae_test:.4f} grade points
  - Root Mean Squared Error: {rmse_test:.4f}

MOST IMPORTANT FEATURES:
  1. {feature_importance.iloc[0]['Feature']}: {feature_importance.iloc[0]['Importance']:.4f}
  2. {feature_importance.iloc[1]['Feature']}: {feature_importance.iloc[1]['Importance']:.4f}
  3. {feature_importance.iloc[2]['Feature']}: {feature_importance.iloc[2]['Importance']:.4f}
  4. {feature_importance.iloc[3]['Feature']}: {feature_importance.iloc[3]['Importance']:.4f}

OUTPUTS GENERATED:
  - 7 Figures saved in 'figures/' directory
  - Trained model saved in 'models/' directory
  - Model metadata saved for reproducibility

CONCLUSION:
The Decision Tree Regressor successfully predicts student final grades with
{r2_test*100:.2f}% accuracy. The model identifies {feature_importance.iloc[0]['Feature']} as the most
important predictor, followed by {feature_importance.iloc[1]['Feature']}. This system can be used
for early intervention to support at-risk students.
""")

print("="*70)
print(" TRAINING COMPLETE")
print("="*70)
