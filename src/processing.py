import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import joblib
import os

class ResumeJobMatcher:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.scaler = StandardScaler()
        self.models_dir = 'models'
        os.makedirs(self.models_dir, exist_ok=True)

    def load_data(self):
        """Load the CSV data"""
        self.df = pd.read_csv(self.data_path)
        print(f"Loaded {len(self.df)} resumes")
        return self.df

    def preprocess_text(self, text):
        """Preprocess text features"""
        if pd.isna(text):
            return ""
        # Simple preprocessing: lowercase, remove punctuation
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def prepare_text_features(self):
        """Prepare text features for modeling"""
        if self.df is None:
            self.load_data()

        # Combine resume text (skills + experience info)
        self.df['resume_text'] = (
            self.df['Skills'].fillna('') + ' ' +
            self.df['Education'].fillna('') + ' ' +
            self.df['Certifications'].fillna('') + ' ' +
            self.df['Experience (Years)'].astype(str) + ' years experience'
        )

        # Use job role as job description
        self.df['job_description'] = self.df['Job Role'].fillna('')

        # Preprocess texts
        self.df['resume_text_processed'] = self.df['resume_text'].apply(self.preprocess_text)
        self.df['job_description_processed'] = self.df['job_description'].apply(self.preprocess_text)

        return self.df

    def calculate_cosine_similarity(self, resume_text, job_text):
        """Calculate cosine similarity between resume and job description"""
        # Transform texts using the pre-fitted vectorizer
        resume_vec = self.vectorizer.transform([resume_text])
        job_vec = self.vectorizer.transform([job_text])

        # Calculate similarity
        similarity = cosine_similarity(resume_vec, job_vec)[0][0]
        return similarity

    def prepare_features_for_model(self):
        """Prepare features for machine learning model"""
        if self.df is None:
            self.prepare_text_features()

        # Fit the vectorizer on all text data
        all_texts = pd.concat([
            self.df['resume_text_processed'],
            self.df['job_description_processed']
        ])
        self.vectorizer.fit(all_texts)

        features = pd.DataFrame()

        # Calculate similarity scores
        similarities = []
        for idx, row in self.df.iterrows():
            sim = self.calculate_cosine_similarity(
                row['resume_text_processed'],
                row['job_description_processed']
            )
            similarities.append(sim)

        features['text_similarity'] = similarities

        # Add other numerical features
        features['experience_years'] = self.df['Experience (Years)']
        features['salary_expectation'] = self.df['Salary Expectation ($)']
        features['projects_count'] = self.df['Projects Count']

        # Scale numerical features
        numerical_cols = ['experience_years', 'salary_expectation', 'projects_count', 'text_similarity']
        features[numerical_cols] = self.scaler.fit_transform(features[numerical_cols])

        return features

    def prepare_target(self):
        """Prepare target variable (AI Score)"""
        return self.df['AI Score (0-100)']

    def split_data(self, features, target, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(features, target, test_size=test_size, random_state=random_state)

    def preprocess_resume_job_texts(self, resume_text, job_description):
        """Preprocess input resume and job description texts"""
        resume_processed = self.preprocess_text(resume_text)
        job_processed = self.preprocess_text(job_description)

        # Calculate similarity
        similarity = self.calculate_cosine_similarity(resume_processed, job_processed)

        return {
            'similarity': similarity,
            'resume_processed': resume_processed,
            'job_processed': job_processed
        }

    def save_scaler(self):
        """Save the fitted scaler"""
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")

    def load_scaler(self):
        """Load the fitted scaler"""
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print(f"Scaler loaded from {scaler_path}")
            return True
        print(f"Scaler not found at {scaler_path}")
        return False

    def save_vectorizer(self):
        """Save the fitted vectorizer"""
        vectorizer_path = os.path.join(self.models_dir, 'vectorizer.pkl')
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"Vectorizer saved to {vectorizer_path}")

    def load_vectorizer(self):
        """Load the fitted vectorizer"""
        vectorizer_path = os.path.join(self.models_dir, 'vectorizer.pkl')
        if os.path.exists(vectorizer_path):
            self.vectorizer = joblib.load(vectorizer_path)
            print(f"Vectorizer loaded from {vectorizer_path}")
            return True
        print(f"Vectorizer not found at {vectorizer_path}")
        return False
