#!/usr/bin/env python3
"""
Quick Demo Script for Video - No Interactive Input Required
Demonstrates the model predictions on sample students
"""

import pickle
import pandas as pd

print("="*70)
print(" STUDENT PERFORMANCE PREDICTION SYSTEM - DEMO")
print("="*70)

# Load model
print("\n[1] Loading trained Decision Tree model...")
with open('models/decision_tree_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/model_metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)

print(f"✓ Model loaded successfully!")
print(f"✓ Model Performance: R² = {metadata['r2_test']:.4f}, MAE = {metadata['mae_test']:.2f}")

# Demo predictions
print("\n" + "="*70)
print(" DEMO PREDICTIONS")
print("="*70)

demo_students = [
    {"name": "High Performer", "studytime": 4, "absences": 2, "G1": 18, "G2": 19},
    {"name": "Average Student", "studytime": 2, "absences": 10, "G1": 10, "G2": 11},
    {"name": "At-Risk Student", "studytime": 1, "absences": 20, "G1": 5, "G2": 6},
    {"name": "Improving Student", "studytime": 3, "absences": 5, "G1": 12, "G2": 15},
]

print("\nFeatures used: Study Time, Absences, G1 (1st period), G2 (2nd period)")
print("-"*70)

for student in demo_students:
    features = [student['studytime'], student['absences'], student['G1'], student['G2']]
    prediction = model.predict([features])[0]
    prediction = max(0, min(20, prediction))  # Clamp between 0-20

    print(f"\n{student['name']}:")
    print(f"  Input: Study Time={student['studytime']}, Absences={student['absences']}, G1={student['G1']}, G2={student['G2']}")
    print(f"  Predicted Final Grade (G3): {prediction:.2f}/20")

    if prediction >= 16:
        status = "EXCELLENT"
    elif prediction >= 14:
        status = "GOOD"
    elif prediction >= 10:
        status = "AVERAGE"
    else:
        status = "AT RISK"
    print(f"  Status: {status}")

# Batch prediction from CSV
print("\n" + "="*70)
print(" BATCH PREDICTION FROM CSV")
print("="*70)

print("\n[2] Loading test data from test_students.csv...")
test_df = pd.read_csv('test_students.csv')
print(f"✓ Loaded {len(test_df)} students")

print("\n[3] Making predictions...")
predictions = model.predict(test_df)
predictions = [max(0, min(20, p)) for p in predictions]

test_df['Predicted_G3'] = predictions
test_df.to_csv('test_students_predictions.csv', index=False)

print("✓ Predictions saved to test_students_predictions.csv")

print("\nResults:")
print("-"*70)
for idx, row in test_df.iterrows():
    print(f"Student {idx+1}: Study={row['studytime']}, Abs={row['absences']}, "
          f"G1={row['G1']}, G2={row['G2']} → Predicted G3={row['Predicted_G3']:.2f}")

print("\n" + "="*70)
print(" DEMO COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  - models/decision_tree_model.pkl (trained model)")
print("  - figures/*.png (7 visualization plots)")
print("  - test_students_predictions.csv (batch predictions)")
print("\n✓ Model is ready for deployment!")
