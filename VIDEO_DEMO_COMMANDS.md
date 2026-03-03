# Student Performance Prediction System - Video Demo Commands

## Setup
```bash
cd "C:\Users\dl009\Downloads\AI Assignment"
```

## 1. Show Project Structure
```bash
ls -la
```

## 2. Show the Dataset
```bash
head -20 Data/student-mat.csv
echo "Total records:"
wc -l Data/student-mat.csv
```

## 3. Show Model Files (Already Trained)
```bash
ls -lh models/
ls -lh figures/
```

## 4. View Model Visualizations
```bash
# Open these images to show in video:
# - figures/Figure_1_Data_Exploration.png
# - figures/Figure_3_Correlation_Matrix.png
# - figures/Figure_4_Actual_vs_Predicted.png
# - figures/Figure_6_Feature_Importance.png
# - figures/Figure_7_Decision_Tree_Structure.png
```

## 5. Run Single Prediction (Interactive Demo)
```bash
python predict_cli.py
# Then select option 1 and enter:
# Study Time: 3
# Absences: 5
# G1: 14
# G2: 15
```

## 6. Run Batch Prediction from CSV
```bash
python predict_cli.py
# Then select option 2
# Enter filename: test_students.csv
```

## 7. View Test Results
```bash
cat test_students_predictions.csv
```

## 8. Quick Single Prediction Examples

### Example 1: High Performer
```
Study Time: 4 (>10 hours/week)
Absences: 2
G1: 18
G2: 19
Expected: ~19-20
```

### Example 2: Average Student
```
Study Time: 2 (2-5 hours/week)
Absences: 10
G1: 10
G2: 11
Expected: ~11-12
```

### Example 3: At-Risk Student
```
Study Time: 1 (<2 hours/week)
Absences: 20
G1: 5
G2: 6
Expected: ~6-7
```

## 9. Show Model Performance
```bash
python predict_cli.py
# Select option 4 to view model metrics
```

## 10. Verify Project Completeness
```bash
python verify_project.py
```

---

## Quick Demo Script (Copy-Paste for Video)

```bash
# Navigate to project
cd "C:\Users\dl009\Downloads\AI Assignment"

# Show files
echo "=== Project Files ==="
ls

# Show trained model exists
echo -e "\n=== Trained Model ==="
ls -lh models/

# Show generated figures
echo -e "\n=== Generated Visualizations ==="
ls -lh figures/

# Show test data
echo -e "\n=== Test Data ==="
cat test_students.csv

# Run batch prediction
echo -e "\n=== Running Predictions ==="
# (Run predict_cli.py interactively and select option 2)

# Show results
echo -e "\n=== Prediction Results ==="
cat test_students_predictions.csv
```

## Features to Highlight in Video

1. **Data Exploration**: Show Figure_1_Data_Exploration.png
2. **Feature Importance**: Show Figure_6_Feature_Importance.png
3. **Model Structure**: Show Figure_7_Decision_Tree_Structure.png
4. **Predictions**: Show actual vs predicted (Figure_4)
5. **CLI Tool**: Interactive prediction demo
6. **Batch Processing**: CSV file predictions

## Model Performance Metrics (to mention)
- R² Score: Check model_metadata.pkl
- Mean Absolute Error (MAE): ~1-2 points
- Features Used: studytime, absences, G1, G2
