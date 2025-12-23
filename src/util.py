import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class ResumeJobMatcher:
    def __init__(self, model_path='models/'):
        self.model_path = model_path
        self.regressor = None
        os.makedirs(model_path, exist_ok=True)

    def train_regressor(self, X_train, y_train, model_type='rf'):
        """Train regression model for matching score prediction"""
        if model_type == 'rf':
            self.regressor = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == 'lr':
            self.regressor = LinearRegression()
        else:
            raise ValueError("Invalid model type")

        self.regressor.fit(X_train, y_train)
        return self.regressor

    def predict_matching_score(self, features):
        """Predict matching score between resume and job"""
        if self.regressor is None:
            raise ValueError("Regressor not trained")
        return self.regressor.predict(features)

    def save_model(self):
        """Save trained model"""
        if self.regressor:
            joblib.dump(self.regressor, os.path.join(self.model_path, 'matching_regressor.pkl'))

    def load_model(self):
        """Load trained model"""
        model_path = os.path.join(self.model_path, 'matching_regressor.pkl')
        if os.path.exists(model_path):
            self.regressor = joblib.load(model_path)
            return True
        return False

    def evaluate_regressor(self, X_test, y_test):
        """Evaluate regression model"""
        if self.regressor is None:
            raise ValueError("Regressor not trained")

        y_pred = self.predict_matching_score(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': np.sqrt(mse)
        }

def preprocess_resume_job_input(resume_text, job_description, experience_years, salary_expectation, projects_count, matcher):
    """Preprocess input for matching prediction"""
    # Get text similarity
    text_data = matcher.preprocess_resume_job_texts(resume_text, job_description)

    # Create feature DataFrame
    features = pd.DataFrame({
        'text_similarity': [text_data['similarity']],
        'experience_years': [experience_years],
        'salary_expectation': [salary_expectation],
        'projects_count': [projects_count]
    })

    # Scale features
    numerical_cols = ['experience_years', 'salary_expectation', 'projects_count', 'text_similarity']
    features[numerical_cols] = matcher.scaler.transform(features[numerical_cols])

    return features, text_data

def extract_text_from_file(uploaded_file):
    """Extract text from uploaded file (PDF, TXT, DOCX)"""
    if uploaded_file is None:
        return ""

    file_extension = uploaded_file.name.split('.')[-1].lower()

    if file_extension == 'txt':
        return uploaded_file.read().decode('utf-8')
    elif file_extension == 'pdf':
        try:
            import PyPDF2
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
        except ImportError:
            raise ImportError("PyPDF2 is required for PDF processing. Install with: pip install PyPDF2")
    elif file_extension in ['docx', 'doc']:
        try:
            from docx import Document
            doc = Document(uploaded_file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except ImportError:
            raise ImportError("python-docx is required for DOCX processing. Install with: pip install python-docx")
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")
