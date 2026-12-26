# =========================================================
# AI-POWERED ATS RESUME SCREENING SYSTEM
# app.py
# =========================================================

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

import sqlite3
import os
import re
import uuid

import joblib
import pandas as pd

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from PyPDF2 import PdfReader
from docx import Document


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "dev-only-secret-key-change-before-deployment"
)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE = os.path.join(
    BASE_DIR,
    "ats.db"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

ALLOWED_EXTENSIONS = {
    "pdf",
    "docx"
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# =========================================================
# ML MODEL CONFIGURATION
# =========================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "ats_final_model.joblib"
)

FEATURE_LIST_PATH = os.path.join(
    BASE_DIR,
    "ats_feature_list.joblib"
)


# =========================================================
# LOAD ML MODEL
# =========================================================

ml_model = None
ml_feature_list = []


try:

    if os.path.exists(MODEL_PATH):

        ml_model = joblib.load(
            MODEL_PATH
        )

        print(
            "ML MODEL LOADED SUCCESSFULLY"
        )

    else:

        print(
            "WARNING: ats_final_model.joblib not found."
        )


    if os.path.exists(FEATURE_LIST_PATH):

        ml_feature_list = joblib.load(
            FEATURE_LIST_PATH
        )

        print(
            "FEATURE LIST LOADED:"
        )

        print(
            ml_feature_list
        )

    else:

        print(
            "WARNING: ats_feature_list.joblib not found."
        )


except Exception as error:

    print(
        "ML MODEL LOADING ERROR:",
        error
    )


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_db():

    conn = sqlite3.connect(
        DATABASE
    )

    conn.row_factory = sqlite3.Row

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    return conn


# =========================================================
# DATABASE INITIALIZATION
# =========================================================

def init_db():

    conn = get_db()

    cursor = conn.cursor()


    # =====================================================
    # USERS TABLE
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            password TEXT NOT NULL,

            role TEXT NOT NULL
                DEFAULT 'candidate'

        )
    """)


    # =====================================================
    # JOBS TABLE
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS jobs (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            title TEXT NOT NULL,

            company TEXT,

            location TEXT,

            experience TEXT,

            qualification TEXT,

            description TEXT,

            skills TEXT,

            recruiter_id INTEGER,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (
                recruiter_id
            )
            REFERENCES users(id)

            ON DELETE CASCADE

        )
    """)


    # =====================================================
    # RESUMES TABLE
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS resumes (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            job_id INTEGER NOT NULL,

            filename TEXT NOT NULL,

            filepath TEXT NOT NULL,

            resume_text TEXT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (
                user_id
            )
            REFERENCES users(id)

            ON DELETE CASCADE,

            FOREIGN KEY (
                job_id
            )
            REFERENCES jobs(id)

            ON DELETE CASCADE

        )
    """)


    # =====================================================
    # DATABASE MIGRATION
    # =====================================================

    cursor.execute(
        "PRAGMA table_info(jobs)"
    )

    existing_columns = [
        row["name"]
        for row in cursor.fetchall()
    ]


    if "experience" not in existing_columns:

        cursor.execute("""
            ALTER TABLE jobs
            ADD COLUMN experience TEXT
        """)


    if "qualification" not in existing_columns:

        cursor.execute("""
            ALTER TABLE jobs
            ADD COLUMN qualification TEXT
        """)


    conn.commit()

    conn.close()


# =========================================================
# FILE VALIDATION
# =========================================================

def allowed_file(filename):

    if not filename:

        return False

    if "." not in filename:

        return False

    extension = filename.rsplit(
        ".",
        1
    )[1].lower()

    return extension in ALLOWED_EXTENSIONS


# =========================================================
# RESUME TEXT EXTRACTION
# =========================================================

def extract_resume_text(
    file_path,
    extension
):

    text = ""


    # =====================================================
    # PDF
    # =====================================================

    if extension == "pdf":

        reader = PdfReader(
            file_path
        )

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:

                text += (
                    page_text
                    + "\n"
                )


    # =====================================================
    # DOCX
    # =====================================================

    elif extension == "docx":

        document = Document(
            file_path
        )

        for paragraph in document.paragraphs:

            if paragraph.text:

                text += (
                    paragraph.text
                    + "\n"
                )


    return text.strip()


# =========================================================
# NORMALIZE TEXT
# =========================================================

def normalize_text(text):

    text = text or ""

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9+#.\s-]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# EXTRACT SKILLS
# =========================================================

def get_skill_list(required_skills):

    required_skills = (
        required_skills or ""
    )

    skills = re.split(
        r"[,;\n]+",
        required_skills
    )

    cleaned_skills = []

    for skill in skills:

        skill = skill.strip()

        if skill:

            cleaned_skills.append(
                skill
            )

    return cleaned_skills


# =========================================================
# ATS SCORE FUNCTION
# =========================================================

def calculate_ats_score(
    resume_text,
    required_skills
):

    resume_text = normalize_text(
        resume_text
    )

    skills_list = get_skill_list(
        required_skills
    )


    matched_skills = []

    missing_skills = []


    # =====================================================
    # SKILL MATCHING
    # =====================================================

    for skill in skills_list:

        normalized_skill = normalize_text(
            skill
        )

        if not normalized_skill:

            continue


        if normalized_skill in resume_text:

            matched_skills.append(
                skill
            )

        else:

            missing_skills.append(
                skill
            )


    # =====================================================
    # SCORE
    # =====================================================

    if skills_list:

        score = (
            len(matched_skills)
            /
            len(skills_list)
        ) * 100

    else:

        score = 0


    score = round(
        score,
        2
    )


    # =====================================================
    # STATUS
    # =====================================================

    if score >= 70:

        prediction = "Shortlisted"

    elif score >= 40:

        prediction = "Under Review"

    else:

        prediction = "Rejected"


    return (
        score,
        matched_skills,
        missing_skills,
        prediction
    )


# =========================================================
# ML FEATURE EXTRACTION
# =========================================================

def extract_ml_features(
    resume_text,
    required_skills=""
):

    text = normalize_text(
        resume_text
    )


    # =====================================================
    # DEFAULT VALUES
    # =====================================================

    features = {

        "age": 25,

        "education_level": "Bachelor",

        "university_tier": "Tier 2",

        "cgpa": 7.5,

        "internships": 0,

        "projects": 0,

        "programming_languages": 0,

        "certifications": 0,

        "experience_years": 0,

        "hackathons": 0,

        "research_papers": 0,

        "skills_score": 0,

        "soft_skills_score": 0,

        "resume_length_words": len(
            text.split()
        ),

        "company_type": "Private"

    }


    # =====================================================
    # AGE
    # =====================================================

    age_match = re.search(
        r"\b(?:age|aged)\s*[:\-]?\s*(\d{2})\b",
        text
    )

    if age_match:

        age = int(
            age_match.group(1)
        )

        if 18 <= age <= 65:

            features["age"] = age


    # =====================================================
    # CGPA
    # =====================================================

    cgpa_match = re.search(
        r"(?:cgpa|gpa)\s*[:\-]?\s*(\d+(?:\.\d+)?)",
        text
    )

    if cgpa_match:

        cgpa = float(
            cgpa_match.group(1)
        )

        if 0 <= cgpa <= 10:

            features["cgpa"] = cgpa


    # =====================================================
    # EDUCATION
    # =====================================================

    if any(
        keyword in text
        for keyword in [
            "phd",
            "doctorate"
        ]
    ):

        features["education_level"] = "PhD"

    elif any(
        keyword in text
        for keyword in [
            "master",
            "mca",
            "mba",
            "msc",
            "m.tech",
            "mtech"
        ]
    ):

        features["education_level"] = "Master"

    elif any(
        keyword in text
        for keyword in [
            "bachelor",
            "bca",
            "btech",
            "b.e",
            "be ",
            "bsc",
            "bba"
        ]
    ):

        features["education_level"] = "Bachelor"


    # =====================================================
    # UNIVERSITY TIER
    # =====================================================

    if any(
        keyword in text
        for keyword in [
            "iit",
            "nit",
            "iiit"
        ]
    ):

        features["university_tier"] = "Tier 1"

    elif any(
        keyword in text
        for keyword in [
            "university",
            "college",
            "institute"
        ]
    ):

        features["university_tier"] = "Tier 2"

    else:

        features["university_tier"] = "Tier 3"


    # =====================================================
    # INTERNSHIPS
    # =====================================================

    internship_matches = re.findall(
        r"\b(?:internship|internships|intern)\b",
        text
    )

    features["internships"] = len(
        internship_matches
    )


    # =====================================================
    # PROJECTS
    # =====================================================

    project_matches = re.findall(
        r"\b(?:project|projects)\b",
        text
    )

    features["projects"] = len(
        project_matches
    )


    # =====================================================
    # PROGRAMMING LANGUAGES
    # =====================================================

    programming_languages = [

        "python",
        "java",
        "javascript",
        "c++",
        "c#",
        "c",
        "php",
        "ruby",
        "go",
        "kotlin",
        "swift",
        "r",
        "sql"

    ]


    programming_count = 0


    for language in programming_languages:

        if language in text:

            programming_count += 1


    features["programming_languages"] = (
        programming_count
    )


    # =====================================================
    # CERTIFICATIONS
    # =====================================================

    certification_matches = re.findall(
        r"\b(?:certification|certifications|certified|certificate)\b",
        text
    )

    features["certifications"] = len(
        certification_matches
    )


    # =====================================================
    # EXPERIENCE
    # =====================================================

    experience_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        text
    )


    if experience_matches:

        try:

            experience_values = [
                float(value)
                for value in experience_matches
            ]

            features["experience_years"] = max(
                experience_values
            )

        except ValueError:

            features["experience_years"] = 0


    # =====================================================
    # HACKATHONS
    # =====================================================

    hackathon_matches = re.findall(
        r"\b(?:hackathon|hackathons)\b",
        text
    )

    features["hackathons"] = len(
        hackathon_matches
    )


    # =====================================================
    # RESEARCH PAPERS
    # =====================================================

    research_matches = re.findall(
        r"\b(?:research paper|research papers|publication|publications|published)\b",
        text
    )

    features["research_papers"] = len(
        research_matches
    )


    # =====================================================
    # SKILLS SCORE
    # =====================================================

    required_skill_list = get_skill_list(
        required_skills
    )


    if required_skill_list:

        matched_count = 0


        for skill in required_skill_list:

            normalized_skill = normalize_text(
                skill
            )

            if normalized_skill in text:

                matched_count += 1


        features["skills_score"] = round(
            (
                matched_count
                /
                len(required_skill_list)
            ) * 100,
            2
        )

    else:

        features["skills_score"] = 0


    # =====================================================
    # SOFT SKILLS SCORE
    # =====================================================

    soft_skills = [

        "communication",
        "leadership",
        "teamwork",
        "problem solving",
        "problem-solving",
        "time management",
        "adaptability",
        "creativity",
        "team player",
        "presentation"

    ]


    soft_skill_count = 0


    for skill in soft_skills:

        if skill in text:

            soft_skill_count += 1


    features["soft_skills_score"] = min(
        100,
        soft_skill_count * 10
    )


    # =====================================================
    # COMPANY TYPE
    # =====================================================

    if any(
        keyword in text
        for keyword in [
            "government",
            "public sector",
            "govt"
        ]
    ):

        features["company_type"] = "Government"

    else:

        features["company_type"] = "Private"


    return features


# =========================================================
# ML PREDICTION
# =========================================================

def predict_with_ml(
    resume_text,
    required_skills=""
):

    if ml_model is None:

        return {

            "ml_prediction": "Model Not Loaded",

            "ml_probability": 0,

            "ml_features": {}

        }


    try:

        features = extract_ml_features(
            resume_text,
            required_skills
        )


        # =================================================
        # CREATE DATAFRAME
        # =================================================

        feature_data = {}


        for feature in ml_feature_list:

            feature_data[feature] = (
                features.get(
                    feature,
                    0
                )
            )


        df = pd.DataFrame(
            [feature_data]
        )


        # =================================================
        # PREDICTION
        # =================================================

        prediction_value = ml_model.predict(
            df
        )[0]


        # =================================================
        # PROBABILITY
        # =================================================

        probability = 0


        if hasattr(
            ml_model,
            "predict_proba"
        ):

            probabilities = (
                ml_model.predict_proba(df)[0]
            )


            if len(probabilities) > 1:

                probability = (
                    float(
                        probabilities[-1]
                    )
                    * 100
                )

            else:

                probability = (
                    float(
                        probabilities[0]
                    )
                    * 100
                )


        probability = round(
            probability,
            2
        )


        # =================================================
        # ML STATUS
        # =================================================

        if str(
            prediction_value
        ).lower() in [
            "1",
            "true",
            "yes",
            "hired",
            "selected",
            "shortlisted"
        ]:

            ml_prediction = "Selected"

        else:

            ml_prediction = "Not Selected"


        return {

            "ml_prediction": ml_prediction,

            "ml_probability": probability,

            "ml_features": features

        }


    except Exception as error:

        print(
            "ML PREDICTION ERROR:",
            error
        )


        return {

            "ml_prediction": "ML Error",

            "ml_probability": 0,

            "ml_features": {}

        }


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template(
        "home.html"
    )


# =========================================================
# REGISTER
# =========================================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()


        email = request.form.get(
            "email",
            ""
        ).strip().lower()


        password = request.form.get(
            "password",
            ""
        )


        role = request.form.get(
            "role",
            "candidate"
        ).strip().lower()


        if not name:

            flash(
                "Name is required.",
                "danger"
            )

            return redirect(
                url_for("register")
            )


        if not email:

            flash(
                "Email is required.",
                "danger"
            )

            return redirect(
                url_for("register")
            )


        email_pattern = (
            r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
        )


        if not re.match(
            email_pattern,
            email
        ):

            flash(
                "Please enter a valid email address.",
                "danger"
            )

            return redirect(
                url_for("register")
            )


        if not password:

            flash(
                "Password is required.",
                "danger"
            )

            return redirect(
                url_for("register")
            )


        if len(password) < 6:

            flash(
                "Password must contain at least 6 characters.",
                "danger"
            )

            return redirect(
                url_for("register")
            )


        if role not in [
            "candidate",
            "recruiter"
        ]:

            role = "candidate"


        hashed_password = (
            generate_password_hash(
                password
            )
        )


        conn = get_db()


        try:

            conn.execute("""
                INSERT INTO users
                (
                    name,
                    email,
                    password,
                    role
                )
                VALUES (?, ?, ?, ?)
            """, (
                name,
                email,
                hashed_password,
                role
            ))


            conn.commit()


            flash(
                "Registration successful. Please login.",
                "success"
            )


            return redirect(
                url_for("login")
            )


        except sqlite3.IntegrityError:

            flash(
                "Email already registered.",
                "danger"
            )


            return redirect(
                url_for("register")
            )


        finally:

            conn.close()


    return render_template(
        "register.html"
    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()


        password = request.form.get(
            "password",
            ""
        )


        conn = get_db()


        user = conn.execute("""
            SELECT *
            FROM users
            WHERE email = ?
        """, (
            email,
        )).fetchone()


        conn.close()


        if user and check_password_hash(
            user["password"],
            password
        ):

            session.clear()


            session["user_id"] = (
                user["id"]
            )

            session["user_name"] = (
                user["name"]
            )

            session["role"] = (
                user["role"]
            )


            flash(
                "Login successful!",
                "success"
            )


            if user["role"] == "recruiter":

                return redirect(
                    url_for(
                        "recruiter_dashboard"
                    )
                )


            return redirect(
                url_for(
                    "candidate_dashboard"
                )
            )


        flash(
            "Invalid email or password.",
            "danger"
        )


    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()


    flash(
        "You have been logged out.",
        "success"
    )


    return redirect(
        url_for("login")
    )


# =========================================================
# DASHBOARD REDIRECT
# =========================================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )


    if session.get("role") == "recruiter":

        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    return redirect(
        url_for(
            "candidate_dashboard"
        )
    )


# =========================================================
# RECRUITER DASHBOARD
# =========================================================

@app.route("/recruiter_dashboard")
def recruiter_dashboard():

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "recruiter":

        flash(
            "Access denied.",
            "danger"
        )

        return redirect(
            url_for(
                "candidate_dashboard"
            )
        )


    conn = get_db()


    jobs = conn.execute("""
        SELECT *
        FROM jobs
        WHERE recruiter_id = ?
        ORDER BY id DESC
    """, (
        session["user_id"],
    )).fetchall()


    recent_candidates = conn.execute("""
        SELECT

            resumes.id,

            resumes.filename,

            resumes.created_at,

            resumes.resume_text,

            users.name,

            users.email,

            jobs.title AS job_title,

            jobs.skills AS required_skills

        FROM resumes

        JOIN users
            ON resumes.user_id = users.id

        JOIN jobs
            ON resumes.job_id = jobs.id

        WHERE jobs.recruiter_id = ?

        ORDER BY resumes.id DESC

        LIMIT 10
    """, (
        session["user_id"],
    )).fetchall()


    conn.close()


    candidates_data = []


    for candidate in recent_candidates:

        score, matched, missing, prediction = (
            calculate_ats_score(
                candidate["resume_text"],
                candidate["required_skills"]
            )
        )


        ml_result = predict_with_ml(
            candidate["resume_text"],
            candidate["required_skills"]
        )


        candidates_data.append({

            "id": candidate["id"],

            "name": candidate["name"],

            "email": candidate["email"],

            "filename": candidate["filename"],

            "job_title": candidate["job_title"],

            "created_at": candidate["created_at"],

            "score": score,

            "ats_score": score,

            "matched_skills": matched,

            "missing_skills": missing,

            "prediction": prediction,

            "ml_prediction": ml_result[
                "ml_prediction"
            ],

            "ml_probability": ml_result[
                "ml_probability"
            ]

        })


    return render_template(

        "recruiter_dashboard.html",

        jobs=jobs,

        candidates=candidates_data

    )


# =========================================================
# CANDIDATE DASHBOARD
# =========================================================

@app.route("/candidate_dashboard")
def candidate_dashboard():

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "candidate":

        flash(
            "Access denied.",
            "danger"
        )

        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    conn = get_db()


    jobs = conn.execute("""
        SELECT *
        FROM jobs
        ORDER BY id DESC
    """).fetchall()


    applications = conn.execute("""
        SELECT

            resumes.id,

            resumes.filename,

            resumes.created_at,

            jobs.id AS job_id,

            jobs.title,

            jobs.company,

            jobs.location,

            jobs.experience,

            jobs.qualification,

            jobs.skills,

            jobs.description,

            resumes.resume_text

        FROM resumes

        JOIN jobs
            ON resumes.job_id = jobs.id

        WHERE resumes.user_id = ?

        ORDER BY resumes.id DESC
    """, (
        session["user_id"],
    )).fetchall()


    conn.close()


    application_data = []


    for application in applications:

        score, matched, missing, prediction = (
            calculate_ats_score(
                application["resume_text"],
                application["skills"]
            )
        )


        ml_result = predict_with_ml(
            application["resume_text"],
            application["skills"]
        )


        application_data.append({

            "id": application["id"],

            "job_id": application["job_id"],

            "title": application["title"],

            "company": application["company"],

            "location": application["location"],

            "experience": application["experience"],

            "qualification": application["qualification"],

            "filename": application["filename"],

            "created_at": application["created_at"],

            "score": score,

            "ats_score": score,

            "matched_skills": matched,

            "missing_skills": missing,

            "prediction": prediction,

            "ml_prediction": ml_result[
                "ml_prediction"
            ],

            "ml_probability": ml_result[
                "ml_probability"
            ]

        })


    return render_template(

        "candidate_dashboard.html",

        jobs=jobs,

        applications=application_data

    )


# =========================================================
# CREATE JOB
# =========================================================

@app.route(
    "/create_job",
    methods=["GET", "POST"]
)
def create_job():

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "recruiter":

        flash(
            "Only recruiters can create jobs.",
            "danger"
        )

        return redirect(
            url_for(
                "candidate_dashboard"
            )
        )


    if request.method == "POST":

        title = request.form.get(
            "title",
            ""
        ).strip()


        company = request.form.get(
            "company",
            ""
        ).strip()


        location = request.form.get(
            "location",
            ""
        ).strip()


        experience = request.form.get(
            "experience",
            ""
        ).strip()


        qualification = request.form.get(
            "qualification",
            ""
        ).strip()


        description = request.form.get(
            "description",
            ""
        ).strip()


        skills = request.form.get(
            "skills",
            ""
        ).strip()


        if not title:

            flash(
                "Job title is required.",
                "danger"
            )

            return redirect(
                url_for("create_job")
            )


        if not skills:

            flash(
                "Please enter at least one required skill.",
                "danger"
            )

            return redirect(
                url_for("create_job")
            )


        conn = get_db()


        conn.execute("""
            INSERT INTO jobs
            (
                title,
                company,
                location,
                experience,
                qualification,
                description,
                skills,
                recruiter_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (

            title,
            company,
            location,
            experience,
            qualification,
            description,
            skills,
            session["user_id"]

        ))


        conn.commit()

        conn.close()


        flash(
            "Job created successfully!",
            "success"
        )


        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    return render_template(
        "create_job.html"
    )


# =========================================================
# UPLOAD RESUME
# =========================================================

@app.route(
    "/upload_resume/<int:job_id>",
    methods=["GET", "POST"]
)
def upload_resume(job_id):

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "candidate":

        flash(
            "Only candidates can upload resumes.",
            "danger"
        )

        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    conn = get_db()


    job = conn.execute("""
        SELECT *
        FROM jobs
        WHERE id = ?
    """, (
        job_id,
    )).fetchone()


    if job is None:

        conn.close()


        flash(
            "Job not found.",
            "danger"
        )


        return redirect(
            url_for(
                "candidate_dashboard"
            )
        )


    if request.method == "GET":

        conn.close()


        return render_template(
            "upload_resume.html",
            job=job
        )


    resume = request.files.get(
        "resume"
    )


    if resume is None or resume.filename == "":

        conn.close()


        flash(
            "Please select a resume file.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    original_filename = secure_filename(
        resume.filename
    )


    if not original_filename:

        conn.close()


        flash(
            "Invalid filename.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    extension = original_filename.rsplit(
        ".",
        1
    )[1].lower()


    if extension not in ALLOWED_EXTENSIONS:

        conn.close()


        flash(
            "Only PDF and DOCX files are allowed.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    existing_application = conn.execute("""
        SELECT id
        FROM resumes
        WHERE user_id = ?
        AND job_id = ?
    """, (
        session["user_id"],
        job_id
    )).fetchone()


    if existing_application:

        conn.close()


        flash(
            "You have already applied for this job.",
            "warning"
        )


        return redirect(
            url_for(
                "resume_result",
                resume_id=existing_application["id"]
            )
        )


    unique_filename = (
        str(uuid.uuid4())
        + "_"
        + original_filename
    )


    file_path = os.path.join(
        UPLOAD_FOLDER,
        unique_filename
    )


    try:

        resume.save(
            file_path
        )


    except Exception as error:

        print(
            "FILE SAVE ERROR:",
            error
        )


        conn.close()


        flash(
            "Unable to save resume file.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    try:

        resume_text = extract_resume_text(
            file_path,
            extension
        )


    except Exception as error:

        print(
            "TEXT EXTRACTION ERROR:",
            error
        )


        if os.path.exists(file_path):

            os.remove(file_path)


        conn.close()


        flash(
            "Unable to read the resume. Please upload a valid PDF or DOCX file.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    if not resume_text.strip():

        if os.path.exists(file_path):

            os.remove(file_path)


        conn.close()


        flash(
            "Could not extract text from this resume. Please upload a text-based PDF or DOCX file.",
            "warning"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    try:

        cursor = conn.cursor()


        cursor.execute("""
            INSERT INTO resumes
            (
                user_id,
                job_id,
                filename,
                filepath,
                resume_text
            )
            VALUES (?, ?, ?, ?, ?)
        """, (

            session["user_id"],

            job_id,

            original_filename,

            file_path,

            resume_text

        ))


        conn.commit()


        resume_id = cursor.lastrowid


        conn.close()


    except Exception as error:

        print(
            "DATABASE ERROR:",
            error
        )


        conn.rollback()

        conn.close()


        if os.path.exists(file_path):

            os.remove(file_path)


        flash(
            "Could not save resume information.",
            "danger"
        )


        return redirect(
            url_for(
                "upload_resume",
                job_id=job_id
            )
        )


    flash(
        "Resume uploaded successfully! ATS and ML analysis completed.",
        "success"
    )


    return redirect(
        url_for(
            "resume_result",
            resume_id=resume_id
        )
    )


# =========================================================
# RESUME RESULT
# =========================================================

@app.route(
    "/resume_result/<int:resume_id>"
)
def resume_result(resume_id):

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    conn = get_db()


    resume = conn.execute("""
        SELECT

            resumes.*,

            jobs.title AS job_title,

            jobs.company AS company,

            jobs.location AS location,

            jobs.experience AS experience,

            jobs.qualification AS qualification,

            jobs.skills AS required_skills,

            jobs.recruiter_id AS recruiter_id,

            users.name AS candidate_name,

            users.email AS candidate_email

        FROM resumes

        JOIN jobs
            ON resumes.job_id = jobs.id

        JOIN users
            ON resumes.user_id = users.id

        WHERE resumes.id = ?
    """, (
        resume_id,
    )).fetchone()


    conn.close()


    if resume is None:

        flash(
            "Resume not found.",
            "danger"
        )

        return redirect(
            url_for("dashboard")
        )


    if (
        session.get("role") == "candidate"
        and resume["user_id"]
        != session["user_id"]
    ):

        flash(
            "Access denied.",
            "danger"
        )

        return redirect(
            url_for(
                "candidate_dashboard"
            )
        )


    if (
        session.get("role") == "recruiter"
        and resume["recruiter_id"]
        != session["user_id"]
    ):

        flash(
            "Access denied.",
            "danger"
        )

        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    # =====================================================
    # EXISTING ATS SCORE
    # =====================================================

    score, matched_skills, missing_skills, prediction = (
        calculate_ats_score(

            resume["resume_text"],

            resume["required_skills"]

        )
    )


    # =====================================================
    # ML ANALYSIS
    # =====================================================

    ml_result = predict_with_ml(

        resume["resume_text"],

        resume["required_skills"]

    )


    return render_template(

        "resume_result.html",

        resume=resume,

        score=score,

        ats_score=score,

        matched_skills=matched_skills,

        missing_skills=missing_skills,

        prediction=prediction,

        ml_prediction=ml_result[
            "ml_prediction"
        ],

        ml_probability=ml_result[
            "ml_probability"
        ],

        ml_features=ml_result[
            "ml_features"
        ]

    )


# =========================================================
# RECRUITER - VIEW CANDIDATES
# =========================================================

@app.route(
    "/candidates/<int:job_id>"
)
def candidates(job_id):

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "recruiter":

        flash(
            "Only recruiters can view candidates.",
            "danger"
        )

        return redirect(
            url_for("dashboard")
        )


    conn = get_db()


    job = conn.execute("""
        SELECT *
        FROM jobs
        WHERE id = ?
        AND recruiter_id = ?
    """, (

        job_id,

        session["user_id"]

    )).fetchone()


    if job is None:

        conn.close()


        flash(
            "Job not found.",
            "danger"
        )


        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    resumes = conn.execute("""
        SELECT

            resumes.id,

            resumes.filename,

            resumes.resume_text,

            resumes.created_at,

            users.name,

            users.email

        FROM resumes

        JOIN users
            ON resumes.user_id = users.id

        WHERE resumes.job_id = ?

        ORDER BY resumes.id DESC
    """, (
        job_id,
    )).fetchall()


    conn.close()


    candidates_data = []


    for resume in resumes:

        score, matched, missing, prediction = (
            calculate_ats_score(

                resume["resume_text"],

                job["skills"]

            )
        )


        ml_result = predict_with_ml(

            resume["resume_text"],

            job["skills"]

        )


        candidates_data.append({

            "id": resume["id"],

            "name": resume["name"],

            "email": resume["email"],

            "filename": resume["filename"],

            "created_at": resume["created_at"],

            "score": score,

            "ats_score": score,

            "matched_skills": matched,

            "missing_skills": missing,

            "prediction": prediction,

            "ml_prediction": ml_result[
                "ml_prediction"
            ],

            "ml_probability": ml_result[
                "ml_probability"
            ]

        })


    # =====================================================
    # RANK BY ML PROBABILITY FIRST
    # =====================================================

    candidates_data.sort(

        key=lambda x: (
            x["ml_probability"],
            x["ats_score"]
        ),

        reverse=True

    )


    for index, candidate in enumerate(
        candidates_data,
        start=1
    ):

        candidate["rank"] = index


    return render_template(

        "candidates.html",

        job=job,

        candidates=candidates_data

    )


# =========================================================
# CANDIDATE RANKING
# =========================================================

@app.route(
    "/candidate_ranking/<int:job_id>"
)
def candidate_ranking(job_id):

    if "user_id" not in session:

        flash(
            "Please login first.",
            "warning"
        )

        return redirect(
            url_for("login")
        )


    if session.get("role") != "recruiter":

        flash(
            "Only recruiters can view candidate ranking.",
            "danger"
        )

        return redirect(
            url_for("dashboard")
        )


    conn = get_db()


    job = conn.execute("""
        SELECT *
        FROM jobs
        WHERE id = ?
        AND recruiter_id = ?
    """, (

        job_id,

        session["user_id"]

    )).fetchone()


    if job is None:

        conn.close()


        flash(
            "Job not found.",
            "danger"
        )


        return redirect(
            url_for(
                "recruiter_dashboard"
            )
        )


    resumes = conn.execute("""
        SELECT

            resumes.id,

            users.name,

            users.email,

            resumes.resume_text

        FROM resumes

        JOIN users
            ON resumes.user_id = users.id

        WHERE resumes.job_id = ?
    """, (
        job_id,
    )).fetchall()


    conn.close()


    candidates_data = []


    for resume in resumes:

        score, matched, missing, prediction = (
            calculate_ats_score(

                resume["resume_text"],

                job["skills"]

            )
        )


        ml_result = predict_with_ml(

            resume["resume_text"],

            job["skills"]

        )


        candidates_data.append({

            "id": resume["id"],

            "name": resume["name"],

            "email": resume["email"],

            "ats_score": score,

            "score": score,

            "matched_skills": matched,

            "missing_skills": missing,

            "prediction": prediction,

            "ml_prediction": ml_result[
                "ml_prediction"
            ],

            "ml_probability": ml_result[
                "ml_probability"
            ]

        })


    # =====================================================
    # ML RANKING
    # =====================================================

    candidates_data.sort(

        key=lambda x: (
            x["ml_probability"],
            x["ats_score"]
        ),

        reverse=True

    )


    # =====================================================
    # ASSIGN RANK
    # =====================================================

    for index, candidate in enumerate(
        candidates_data,
        start=1
    ):

        candidate["rank"] = index


    return render_template(

        "candidate_ranking.html",

        job=job,

        candidates=candidates_data

    )


# =========================================================
# DELETE DUPLICATE / OLD RESUME RECORDS
# =========================================================

@app.route(
    "/remove_duplicate_resumes"
)
def remove_duplicate_resumes():

    if "user_id" not in session:

        return redirect(
            url_for("login")
        )


    if session.get("role") != "recruiter":

        flash(
            "Access denied.",
            "danger"
        )

        return redirect(
            url_for("dashboard")
        )


    conn = get_db()


    duplicates = conn.execute("""
        SELECT
            r1.id,
            r1.filepath
        FROM resumes r1
        WHERE EXISTS (

            SELECT 1

            FROM resumes r2

            WHERE r2.user_id = r1.user_id

            AND r2.job_id = r1.job_id

            AND r2.id > r1.id

        )
    """).fetchall()


    deleted_count = 0


    for duplicate in duplicates:

        filepath = duplicate["filepath"]


        if (
            filepath
            and
            os.path.exists(filepath)
        ):

            try:

                os.remove(filepath)

            except OSError:

                pass


        conn.execute("""
            DELETE FROM resumes
            WHERE id = ?
        """, (
            duplicate["id"],
        ))


        deleted_count += 1


    conn.commit()

    conn.close()


    flash(
        f"{deleted_count} duplicate resume(s) removed.",
        "success"
    )


    return redirect(
        url_for(
            "recruiter_dashboard"
        )
    )


# =========================================================
# ERROR HANDLER - FILE TOO LARGE
# =========================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Resume file is too large. Maximum size is 10 MB.",
        "danger"
    )

    return redirect(
        url_for(
            "candidate_dashboard"
        )
    )


# =========================================================
# ERROR HANDLER - PAGE NOT FOUND
# =========================================================

@app.errorhandler(404)
def page_not_found(error):

    return """

    <h2 style="text-align:center;margin-top:100px;">
        404 - Page Not Found
    </h2>

    <p style="text-align:center;">
        <a href="/">Go to Home</a>
    </p>

    """, 404


# =========================================================
# APPLICATION START
# =========================================================

if __name__ == "__main__":

    init_db()


    print("=" * 60)

    print(
        "AI-POWERED ATS RESUME SCREENING SYSTEM"
    )

    print("=" * 60)

    print(
        "ML Model :",
        "Loaded" if ml_model else "Not Loaded"
    )

    print(
        "Features :",
        ml_feature_list
    )

    print(
        "Home     : http://127.0.0.1:5000/"
    )

    print(
        "Login    : http://127.0.0.1:5000/login"
    )

    print(
        "Register : http://127.0.0.1:5000/register"
    )

    print(
        "Dashboard: http://127.0.0.1:5000/dashboard"
    )

    print("=" * 60)


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )