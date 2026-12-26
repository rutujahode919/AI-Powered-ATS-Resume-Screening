# AI-Powered ATS Resume Screening and Candidate Ranking System

## Project Overview
The AI-Powered ATS Resume Screening and Candidate Ranking System is a web-based application developed using Flask and Machine Learning.

The system helps recruiters screen resumes, evaluate candidate profiles, match skills with job requirements, and rank candidates based on their qualifications.

## Key Features
- User Registration and Login
- Recruiter and Candidate Dashboard
- Job Creation and Management
- Resume Upload (PDF and DOCX)
- Automatic Resume Text Extraction
- Skill-Based Resume Matching
- Machine Learning-Based Candidate Prediction
- Candidate Ranking System
- ATS Score and Application Status

## Technologies Used
- Python
- Flask
- Machine Learning
- Scikit-learn
- Pandas
- SQLite
- HTML
- CSS
- JavaScript

## Machine Learning Model
The project uses a Logistic Regression model with a Scikit-learn Pipeline.

The model processes candidate-related features and predicts candidate suitability.

## Project Structure

```text
AI_ATS_RESUME_SYSTEM/
│
├── app.py
├── train_model.py
├── requirements.txt
├── ats_final_model.joblib
├── ats_feature_list.joblib
├── ats_model_info.joblib
├── .gitignore
├── README.md
│
└── templates/
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd AI_ATS_RESUME_SYSTEM
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the application:

```bash
python app.py
```

7. Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Project Type
MCA Academic Project

## Author
Rutuja Hode

MCA – Data Science