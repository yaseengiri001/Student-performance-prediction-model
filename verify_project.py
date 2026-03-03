#!/usr/bin/env python3
"""
Project Verification Script
Checks if all components are properly set up
"""

import os
import sys

def check_file(filepath, description):
    """Check if a file exists"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"[OK] {description}: {filepath} ({size} bytes)")
        return True
    else:
        print(f"[FAIL] {description}: {filepath} NOT FOUND")
        return False

def check_directory(dirpath, description):
    """Check if a directory exists and list contents"""
    if os.path.exists(dirpath) and os.path.isdir(dirpath):
        files = os.listdir(dirpath)
        print(f"[OK] {description}: {dirpath} ({len(files)} files)")
        return True
    else:
        print(f"[FAIL] {description}: {dirpath} NOT FOUND")
        return False

def check_imports():
    """Check if required packages are installed"""
    print("\n" + "="*60)
    print("CHECKING PYTHON PACKAGES")
    print("="*60)

    packages = [
        'numpy',
        'pandas',
        'matplotlib',
        'seaborn',
        'sklearn',
        'colorama',
        'pickle'
    ]

    all_installed = True
    for package in packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            elif package == 'pickle':
                import pickle
            else:
                __import__(package)
            print(f"[OK] {package} is installed")
        except ImportError:
            print(f"[FAIL] {package} is NOT installed")
            all_installed = False

    return all_installed

def main():
    print("="*60)
    print("STUDENT PERFORMANCE PREDICTION - PROJECT VERIFICATION")
    print("="*60)

    all_checks = []

    # Check main files
    print("\nCHECKING MAIN FILES")
    print("-"*60)
    all_checks.append(check_file("STUDENT PERFORMANCE PREDICTION PIPELINE.py", "Training Pipeline"))
    all_checks.append(check_file("student_predictor_cli.py", "CLI Interface"))
    all_checks.append(check_file("requirements.txt", "Requirements"))
    all_checks.append(check_file("README.md", "README"))
    all_checks.append(check_file("test_students.csv", "Test Data"))

    # Check data directory
    print("\nCHECKING DATA DIRECTORY")
    print("-"*60)
    all_checks.append(check_directory("Data", "Data Directory"))
    all_checks.append(check_file("Data/student-mat.csv", "Dataset"))

    # Check models directory
    print("\nCHECKING MODELS DIRECTORY")
    print("-"*60)
    all_checks.append(check_directory("models", "Models Directory"))
    all_checks.append(check_file("models/linear_regression_model.pkl", "Linear Regression Model"))
    all_checks.append(check_file("models/decision_tree_model.pkl", "Decision Tree Model"))

    # Check figures directory
    print("\nCHECKING FIGURES DIRECTORY")
    print("-"*60)
    all_checks.append(check_directory("figures", "Figures Directory"))

    expected_figures = [
        "correlation_matrix.png",
        "data_exploration.png",
        "outlier_boxplots.png",
        "lr_actual_vs_predicted.png",
        "dt_actual_vs_predicted.png",
        "residual_plots.png",
        "dt_feature_importance.png"
    ]

    for fig in expected_figures:
        all_checks.append(check_file(f"figures/{fig}", fig))

    # Check packages
    all_checks.append(check_imports())

    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)

    passed = sum(all_checks)
    total = len(all_checks)
    percentage = (passed / total) * 100

    print(f"Checks Passed: {passed}/{total} ({percentage:.1f}%)")

    if all(all_checks):
        print("\n[SUCCESS] ALL CHECKS PASSED!")
        print("Your project is ready to use.")
        print("\nNext steps:")
        print("1. Test the CLI: python student_predictor_cli.py")
        print("2. Set up GitHub repository")
        print("3. Start writing your report")
    else:
        print("\n[WARNING] SOME CHECKS FAILED")
        print("Please review the errors above and fix them.")
        print("\nIf models are missing, run:")
        print('  python "STUDENT PERFORMANCE PREDICTION PIPELINE.py"')
        print("\nIf packages are missing, run:")
        print("  pip install -r requirements.txt")

    print("="*60)

if __name__ == "__main__":
    main()
