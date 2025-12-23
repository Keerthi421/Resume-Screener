#!/usr/bin/env python3
"""
Script to train the AI Resume-Job Matching model
"""

from src.processing import ResumeJobMatcher
from src.util import ResumeJobMatcher as MatcherUtil

def main():
    # Initialize components
    data_path = "data/AI_Resume_Screening.csv"
    matcher = ResumeJobMatcher(data_path)
    model_matcher = MatcherUtil()

    print("🚀 Training AI Resume-Job Matching Model...")

    try:
        # Load and preprocess data
        print("📊 Loading and preprocessing data...")
        matcher.load_data()
        matcher.prepare_text_features()
        features = matcher.prepare_features_for_model()
        target = matcher.prepare_target()

        print(f"✅ Processed {len(features)} resume-job pairs")

        # Split data
        X_train, X_test, y_train, y_test = matcher.split_data(features, target)
        print(f"📈 Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")

        # Train model
        print("🤖 Training regression model...")
        model_matcher.train_regressor(X_train, y_train)

        # Evaluate
        eval_results = model_matcher.evaluate_regressor(X_test, y_test)
        print("📊 Model Performance:")
        print(f"   R² Score: {eval_results['r2']:.3f}")
        print(f"   Mean Absolute Error: {eval_results['mae']:.2f}")
        print(f"   Root Mean Squared Error: {eval_results['rmse']:.2f}")

        # Save model
        print("💾 Saving model...")
        model_matcher.save_model()
        matcher.save_scaler()  # Save the scaler as well
        matcher.save_vectorizer()  # Save the vectorizer as well
        print("✅ Model, scaler, and vectorizer saved successfully!")

        print("\n🎉 Training complete! You can now run the Streamlit app.")
        print("💡 The model predicts matching scores between resumes and job descriptions.")

    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()