import streamlit as st
import pandas as pd
import numpy as np
from src.processing import ResumeJobMatcher
from src.util import ResumeJobMatcher as MatcherUtil, preprocess_resume_job_input, extract_text_from_file
import os

# Page configuration
st.set_page_config(
    page_title="AI Resume-Job Matcher",
    page_icon="🎯",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .score-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .matching-score {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
    }
    .high-match { color: #28a745; }
    .medium-match { color: #ffc107; }
    .low-match { color: #dc3545; }
    .similarity-bar {
        height: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<div class="main-header">🎯 AI Resume-Job Matcher</div>', unsafe_allow_html=True)
    st.markdown("Upload your resume and paste a job description to get an AI-powered matching score!")

    # Initialize components
    data_path = "data/AI_Resume_Screening.csv"
    matcher = ResumeJobMatcher(data_path)
    model_matcher = MatcherUtil()

    # Load model
    try:
        model_loaded = model_matcher.load_model()
        scaler_loaded = matcher.load_scaler()  # Load the scaler as well
        vectorizer_loaded = matcher.load_vectorizer()  # Load the vectorizer as well
        if not model_loaded or not scaler_loaded or not vectorizer_loaded:
            st.warning("⚠️ Model, scaler, or vectorizer not found. Training model...")
            train_model(matcher, model_matcher)
    except:
        st.warning("⚠️ Model, scaler, or vectorizer not found. Training model...")
        train_model(matcher, model_matcher)

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📄 Resume Upload")
        resume_option = st.radio("Choose input method:", ["Upload File", "Paste Text"])

        resume_text = ""
        if resume_option == "Upload File":
            uploaded_file = st.file_uploader("Upload your resume (PDF, TXT, DOCX)", type=['pdf', 'txt', 'docx'])
            if uploaded_file:
                try:
                    resume_text = extract_text_from_file(uploaded_file)
                    st.success("✅ Resume uploaded successfully!")
                    with st.expander("Preview extracted text"):
                        st.text_area("Resume Content", resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text, height=200)
                except Exception as e:
                    st.error(f"❌ Error processing file: {str(e)}")
        else:
            resume_text = st.text_area("Paste your resume text here", height=300)

        # Additional resume details
        st.subheader("📊 Additional Details")
        experience_years = st.slider("Years of Experience", 0, 20, 2)
        salary_expectation = st.number_input("Salary Expectation ($)", 30000, 200000, 60000)
        projects_count = st.slider("Number of Projects", 0, 50, 5)

    with col2:
        st.subheader("💼 Job Description")
        job_description = st.text_area("Paste the job description here", height=400)

        if st.button("🔍 Calculate Matching Score", type="primary", use_container_width=True):
            if not resume_text.strip():
                st.error("❌ Please provide resume content")
                return
            if not job_description.strip():
                st.error("❌ Please provide job description")
                return

            with st.spinner("Analyzing match..."):
                try:
                    # Preprocess and get features
                    features, text_data = preprocess_resume_job_input(
                        resume_text, job_description, experience_years,
                        salary_expectation, projects_count, matcher
                    )

                    # Predict matching score
                    predicted_score = model_matcher.predict_matching_score(features)[0]

                    # Display results
                    st.markdown('<div class="score-card">', unsafe_allow_html=True)
                    st.subheader("🎯 Matching Score")

                    # Score display with color coding
                    score_percentage = min(100, max(0, predicted_score))
                    if score_percentage >= 80:
                        color_class = "high-match"
                        recommendation = "🌟 Excellent Match!"
                    elif score_percentage >= 60:
                        color_class = "medium-match"
                        recommendation = "👍 Good Match"
                    else:
                        color_class = "low-match"
                        recommendation = "⚠️ Low Match"

                    st.markdown(f'<div class="matching-score {color_class}">{score_percentage:.1f}/100</div>', unsafe_allow_html=True)
                    st.markdown(f"<h4>{recommendation}</h4>", unsafe_allow_html=True)

                    # Progress bar for visual representation
                    st.progress(score_percentage / 100)

                    st.markdown('</div>', unsafe_allow_html=True)

                    # Detailed breakdown
                    st.subheader("📈 Match Analysis")

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Text Similarity", f"{text_data['similarity']:.2f}")
                        st.metric("Experience Factor", f"{experience_years} years")

                    with col_b:
                        st.metric("Salary Alignment", f"${salary_expectation:,}")
                        st.metric("Projects Count", projects_count)

                    # Recommendations
                    st.subheader("💡 Recommendations")
                    if score_percentage >= 80:
                        st.success("✅ Your resume is well-matched! Consider applying.")
                    elif score_percentage >= 60:
                        st.warning("🤔 Good match, but consider tailoring your resume further.")
                    else:
                        st.error("❌ Significant gap detected. Consider skill development or different opportunities.")

                except Exception as e:
                    st.error(f"❌ Error calculating match: {str(e)}")

def train_model(matcher, model_matcher):
    """Train the matching model"""
    try:
        # Load and preprocess data
        matcher.load_data()
        matcher.prepare_text_features()
        features = matcher.prepare_features_for_model()
        target = matcher.prepare_target()

        # Split data
        X_train, X_test, y_train, y_test = matcher.split_data(features, target)

        # Train model
        model_matcher.train_regressor(X_train, y_train)

        # Evaluate
        eval_results = model_matcher.evaluate_regressor(X_test, y_test)
        st.success(f"✅ Model trained! R²: {eval_results['r2']:.3f}, RMSE: {eval_results['rmse']:.2f}")

        # Save model
        model_matcher.save_model()
        matcher.save_scaler()  # Save the scaler as well
        matcher.save_vectorizer()  # Save the vectorizer as well

    except Exception as e:
        st.error(f"❌ Error training model: {str(e)}")

if __name__ == "__main__":
    main()
