#!/usr/bin/env python3
# ==========================================
# STUDENT PERFORMANCE PREDICTOR - CLI
# Interactive Command Line Interface
# Decision Tree Regressor Model
# ==========================================

import os
import pickle
import numpy as np
import pandas as pd
from colorama import init, Fore, Style

# Initialize colorama for colored terminal output
init(autoreset=True)

class StudentPerformancePredictor:
    """CLI application for predicting student final grades using Decision Tree"""

    def __init__(self):
        self.model = None
        self.features = ['studytime', 'absences', 'G1', 'G2']
        self.load_model()

    def load_model(self):
        """Load trained Decision Tree model from disk"""
        try:
            with open('models/decision_tree_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            with open('models/model_metadata.pkl', 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"{Fore.GREEN}[SUCCESS] Decision Tree model loaded successfully{Style.RESET_ALL}")
            print(f"Model Performance: R2 = {self.metadata['r2_test']:.4f}, MAE = {self.metadata['mae_test']:.2f}")
        except FileNotFoundError:
            print(f"{Fore.RED}[ERROR] Model files not found!")
            print(f"{Fore.YELLOW}Please run 'student_performance_dt.py' first to train the model.{Style.RESET_ALL}")
            exit(1)

    def print_header(self):
        """Print application header"""
        print("\n" + "="*70)
        print(f"{Fore.CYAN}{'STUDENT PERFORMANCE PREDICTION SYSTEM':^70}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'Decision Tree Regressor Model':^70}{Style.RESET_ALL}")
        print("="*70)
        print(f"{Fore.YELLOW}Predict final grades (G3) based on student data{Style.RESET_ALL}")
        print("="*70 + "\n")

    def print_menu(self):
        """Display main menu"""
        print(f"\n{Fore.CYAN}MAIN MENU{Style.RESET_ALL}")
        print("-" * 50)
        print("1. Single Student Prediction")
        print("2. Batch Prediction from CSV")
        print("3. View Feature Information")
        print("4. View Model Performance")
        print("5. Exit")
        print("-" * 50)

    def get_user_input(self):
        """Get student data from user"""
        print(f"\n{Fore.YELLOW}Enter Student Information:{Style.RESET_ALL}")
        print("-" * 50)

        try:
            studytime = int(input("Study Time (1-4, where 1=<2hrs, 2=2-5hrs, 3=5-10hrs, 4=>10hrs): "))
            if studytime < 1 or studytime > 4:
                print(f"{Fore.RED}Invalid input! Study time must be between 1 and 4.{Style.RESET_ALL}")
                return None

            absences = int(input("Number of Absences (0-93): "))
            if absences < 0 or absences > 93:
                print(f"{Fore.RED}Invalid input! Absences must be between 0 and 93.{Style.RESET_ALL}")
                return None

            g1 = int(input("First Period Grade - G1 (0-20): "))
            if g1 < 0 or g1 > 20:
                print(f"{Fore.RED}Invalid input! G1 must be between 0 and 20.{Style.RESET_ALL}")
                return None

            g2 = int(input("Second Period Grade - G2 (0-20): "))
            if g2 < 0 or g2 > 20:
                print(f"{Fore.RED}Invalid input! G2 must be between 0 and 20.{Style.RESET_ALL}")
                return None

            return [studytime, absences, g1, g2]

        except ValueError:
            print(f"{Fore.RED}Invalid input! Please enter numeric values only.{Style.RESET_ALL}")
            return None

    def predict(self, data):
        """Predict using Decision Tree model"""
        prediction = self.model.predict([data])[0]
        return max(0, min(20, prediction))  # Clamp between 0 and 20

    def display_prediction(self, prediction, input_data):
        """Display prediction result with detailed analysis"""
        print(f"\n{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}PREDICTION RESULT{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}")

        print(f"\nInput Data:")
        print(f"  Study Time: {input_data[0]}")
        print(f"  Absences: {input_data[1]}")
        print(f"  First Period Grade (G1): {input_data[2]}")
        print(f"  Second Period Grade (G2): {input_data[3]}")

        print(f"\n{Fore.YELLOW}Predicted Final Grade (G3): {prediction:.2f}/20{Style.RESET_ALL}")

        # Performance interpretation
        if prediction >= 16:
            performance = "Excellent"
            color = Fore.GREEN
            recommendation = "Student is performing exceptionally well. Continue current study habits."
        elif prediction >= 14:
            performance = "Very Good"
            color = Fore.CYAN
            recommendation = "Strong performance. Minor improvements could lead to excellence."
        elif prediction >= 12:
            performance = "Good"
            color = Fore.BLUE
            recommendation = "Satisfactory performance. Focus on consistent study habits."
        elif prediction >= 10:
            performance = "Satisfactory"
            color = Fore.YELLOW
            recommendation = "Passing grade. Consider increasing study time and reducing absences."
        else:
            performance = "Needs Improvement"
            color = Fore.RED
            recommendation = "At-risk student. Immediate intervention recommended."

        print(f"\nPerformance Level: {color}{performance}{Style.RESET_ALL}")
        print(f"Recommendation: {recommendation}")

        # Model confidence (based on MAE)
        mae = self.metadata['mae_test']
        print(f"\nPrediction Range (95% confidence): {max(0, prediction-2*mae):.2f} - {min(20, prediction+2*mae):.2f}")

        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}\n")

    def batch_prediction(self):
        """Perform batch predictions from CSV file"""
        print(f"\n{Fore.YELLOW}Batch Prediction Mode{Style.RESET_ALL}")
        print("-" * 50)
        filename = input("Enter CSV filename (with path): ").strip()

        try:
            df = pd.read_csv(filename)

            # Check if required columns exist
            missing_cols = [col for col in self.features if col not in df.columns]
            if missing_cols:
                print(f"{Fore.RED}Error: Missing columns: {missing_cols}{Style.RESET_ALL}")
                return

            # Make predictions
            X = df[self.features]
            df['Predicted_G3'] = self.model.predict(X)

            # Add performance categories
            def categorize_performance(grade):
                if grade >= 16: return "Excellent"
                elif grade >= 14: return "Very Good"
                elif grade >= 12: return "Good"
                elif grade >= 10: return "Satisfactory"
                else: return "Needs Improvement"

            df['Performance_Level'] = df['Predicted_G3'].apply(categorize_performance)

            # Save results
            output_file = filename.replace('.csv', '_predictions.csv')
            df.to_csv(output_file, index=False)

            print(f"{Fore.GREEN}[SUCCESS] Predictions completed!{Style.RESET_ALL}")
            print(f"Results saved to: {Fore.CYAN}{output_file}{Style.RESET_ALL}")
            print(f"\nFirst 10 predictions:")
            print(df[self.features + ['Predicted_G3', 'Performance_Level']].head(10).to_string(index=False))

            # Summary statistics
            print(f"\n{Fore.CYAN}Summary Statistics:{Style.RESET_ALL}")
            print(f"Total students: {len(df)}")
            print(f"Average predicted grade: {df['Predicted_G3'].mean():.2f}")
            print(f"Performance distribution:")
            print(df['Performance_Level'].value_counts().to_string())

        except FileNotFoundError:
            print(f"{Fore.RED}Error: File not found!{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}Error: {str(e)}{Style.RESET_ALL}")

    def show_feature_info(self):
        """Display information about features"""
        print(f"\n{Fore.CYAN}FEATURE INFORMATION{Style.RESET_ALL}")
        print("="*70)
        print(f"\n{Fore.YELLOW}1. Study Time (studytime){Style.RESET_ALL}")
        print("   Range: 1-4")
        print("   1 = <2 hours per week")
        print("   2 = 2-5 hours per week")
        print("   3 = 5-10 hours per week")
        print("   4 = >10 hours per week")

        print(f"\n{Fore.YELLOW}2. Absences{Style.RESET_ALL}")
        print("   Range: 0-93")
        print("   Number of school absences")

        print(f"\n{Fore.YELLOW}3. First Period Grade (G1){Style.RESET_ALL}")
        print("   Range: 0-20")
        print("   Grade from the first period")

        print(f"\n{Fore.YELLOW}4. Second Period Grade (G2){Style.RESET_ALL}")
        print("   Range: 0-20")
        print("   Grade from the second period")

        print(f"\n{Fore.YELLOW}Target: Final Grade (G3){Style.RESET_ALL}")
        print("   Range: 0-20")
        print("   Final grade to be predicted")

        print(f"\n{Fore.CYAN}Feature Importance (from trained model):{Style.RESET_ALL}")
        for feature, importance in self.metadata['feature_importance'].items():
            print(f"   {feature}: {importance:.4f} ({importance*100:.2f}%)")

        print("="*70 + "\n")

    def show_model_performance(self):
        """Display model performance metrics"""
        print(f"\n{Fore.CYAN}MODEL PERFORMANCE METRICS{Style.RESET_ALL}")
        print("="*70)
        print(f"\nModel: Decision Tree Regressor")
        print(f"Training Set Size: {self.metadata['train_size']} samples")
        print(f"Testing Set Size: {self.metadata['test_size']} samples")

        print(f"\n{Fore.YELLOW}Performance on Testing Set:{Style.RESET_ALL}")
        print(f"  R2 Score: {self.metadata['r2_test']:.4f} ({self.metadata['r2_test']*100:.2f}% variance explained)")
        print(f"  Mean Absolute Error (MAE): {self.metadata['mae_test']:.4f} grade points")
        print(f"  Root Mean Squared Error (RMSE): {self.metadata['rmse_test']:.4f}")

        print(f"\n{Fore.YELLOW}Best Hyperparameters:{Style.RESET_ALL}")
        for param, value in self.metadata['best_params'].items():
            print(f"  {param}: {value}")

        print(f"\n{Fore.YELLOW}Feature Importance:{Style.RESET_ALL}")
        sorted_features = sorted(self.metadata['feature_importance'].items(),
                                key=lambda x: x[1], reverse=True)
        for idx, (feature, importance) in enumerate(sorted_features, 1):
            print(f"  {idx}. {feature}: {importance:.4f} ({importance*100:.2f}%)")

        print("\n" + "="*70 + "\n")

    def run(self):
        """Main application loop"""
        self.print_header()

        while True:
            self.print_menu()
            choice = input(f"\n{Fore.CYAN}Enter your choice (1-5): {Style.RESET_ALL}").strip()

            if choice == '1':
                data = self.get_user_input()
                if data:
                    prediction = self.predict(data)
                    self.display_prediction(prediction, data)

            elif choice == '2':
                self.batch_prediction()

            elif choice == '3':
                self.show_feature_info()

            elif choice == '4':
                self.show_model_performance()

            elif choice == '5':
                print(f"\n{Fore.GREEN}Thank you for using the Student Performance Prediction System!{Style.RESET_ALL}")
                print("Goodbye!\n")
                break

            else:
                print(f"{Fore.RED}Invalid choice! Please enter a number between 1 and 5.{Style.RESET_ALL}")

if __name__ == "__main__":
    app = StudentPerformancePredictor()
    app.run()
