from flask import Flask, render_template, request, jsonify, session, redirect, url_for  # type: ignore
import sqlite3
import base64
import pickle
import numpy as np  # type: ignore
import cv2  # type: ignore
import os
from datetime import datetime
from functools import wraps

# ================== CONFIG ==================
app = Flask(__name__)
app.secret_key = "vel_tech_secret_key_2024" # Required for sessions

from werkzeug.utils import secure_filename  # type: ignore
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads', 'materials')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ================== ACADEMIC TIMETABLE ==================
# Overall attendance is strictly 08:15 to 09:00
# Subject periods follow a standard day-order
TIMETABLE = {
    "Overall Attendance": {"start": "08:15", "end": "09:00"},
    "Python Programming": {"start": "09:00", "end": "10:00"},
    "Data Structures": {"start": "10:00", "end": "11:00"},
    "Machine Learning": {"start": "11:15", "end": "12:15"},
    "Cloud Computing": {"start": "12:15", "end": "13:15"},
    "Ethics & Values": {"start": "14:00", "end": "15:00"},
    "Mathematics IV": {"start": "15:00", "end": "16:00"}
}

def is_within_time_window(subject):
    if subject not in TIMETABLE:
        return True, "" # Default to true for unscheduled things
    
    now = datetime.now().strftime("%H:%M")
    start = TIMETABLE[subject]["start"]
    end = TIMETABLE[subject]["end"]
    
    if start <= now <= end:
        return True, ""
    
    if now < start:
        return False, f"Too early! {subject} starts at {start}."
    else:
        return False, f"Too late! {subject} window was {start} to {end}."

# ================== SECURITY & HASHING ==================
from werkzeug.security import generate_password_hash, check_password_hash  # type: ignore

# Decorator to protect routes
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "logged_in" not in session:
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated_function


def faculty_or_admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("logged_in") and not session.get("faculty_logged_in"):
            return jsonify({"success": False, "message": "Faculty or Admin login required."}), 401
        return f(*args, **kwargs)
    return decorated_function

# ================== AUTH ROUTES ==================
@app.route("/login")
def login_page():
    return render_template("login.html")

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.json or {}
    role = (data.get("role") or "admin").strip().lower()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if role == "student":
        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute("SELECT name, roll_number FROM students WHERE roll_number = ?", (username,))
        student = c.fetchone()
        conn.close()
        if not student:
            return jsonify({"success": False, "message": "Student Roll Number not found. Please register first."})
        session["student_roll"] = student[1]
        session["student_name"] = student[0]
        return jsonify({"success": True, "redirect": "/dashboard", "roll": student[1]})

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT password_hash FROM admins WHERE username = ?", (username.lower(),))
    user_record = c.fetchone()
    conn.close()

    if not user_record:
        return jsonify({"success": False, "message": "Admin user not found."})

    if check_password_hash(user_record[0], password):
        if role == "faculty":
            session.pop("logged_in", None)
            session.pop("admin_user", None)
            session["faculty_logged_in"] = True
            session["faculty_id"] = username.lower()
            return jsonify({"success": True, "redirect": "/faculty_dashboard", "faculty_id": username.lower()})
        session.pop("faculty_logged_in", None)
        session.pop("faculty_id", None)
        session["logged_in"] = True
        session["admin_user"] = username.lower()
        return jsonify({"success": True, "redirect": "/report"})

    return jsonify({"success": False, "message": "Incorrect password. Please try again."})


@app.route("/api/register_account", methods=["POST"])
def api_register_account():
    data = request.json or {}
    role = (data.get("role") or "student").strip().lower()
    name = (data.get("name") or "").strip()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if role == "student":
        if not name or not username:
            conn.close()
            return jsonify({"success": False, "message": "Student name and roll number are required."})
        try:
            # Create student record with a blank 150x150 placeholder until biometric face is captured
            placeholder = pickle.dumps(np.zeros((150, 150), dtype=np.uint8))
            c.execute(
                "INSERT INTO students (name, roll_number, face_encoding, registered_at) VALUES (?, ?, ?, ?)",
                (name, username, placeholder, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()
            return jsonify({"success": True, "message": f"Student {name} ({username}) registered! You can now sign in."})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"success": False, "message": "Roll number already registered. Please sign in."})
    else:
        if not username or not password:
            conn.close()
            return jsonify({"success": False, "message": "Username and password are required."})
        try:
            c.execute(
                "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                (username.lower(), generate_password_hash(password)),
            )
            conn.commit()
            conn.close()
            return jsonify({"success": True, "message": f"Account '{username.lower()}' created! You can now sign in."})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"success": False, "message": "Username already exists."})

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


# ================== FACE RECOGNITION CONFIG ==================
# ... (rest of the config)
# Try to import face_recognition (requires dlib/cmake)
# If it fails, we use OpenCV's built-in Haar Cascades and LBPH
try:
    import face_recognition  # type: ignore
    USE_FACE_RECOGNITION = True
    print("[INFO] Using high-accuracy face_recognition library.")
except ImportError:
    USE_FACE_RECOGNITION = False
    print("[WARNING] face_recognition not found. Using OpenCV Fallback.")

# Path to OpenCV Face Detection model (included with opencv-python)
HAAR_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

# ================== EMOTION DETECTION ==================
def detect_emotion(text):
    text = text.lower()

    emotions = {
        "Happy 😄": ["happy", "good", "great", "awesome", "excited", "love"],
        "Sad 😢": ["sad", "down", "depressed", "lonely", "cry"],
        "Angry 😡": ["angry", "mad", "hate", "irritated", "annoyed"],
        "Stressed 😟": ["stress", "stressed", "tension", "pressure", "worried", "exam"],
        "Confused 😕": ["confused", "dont understand", "no idea", "doubt"]
    }

    detected_emotions = []

    for emotion, keywords in emotions.items():
        if any(word in text for word in keywords):
            detected_emotions.append(str(emotion))  # type: ignore

    if detected_emotions:
        return ", ".join(detected_emotions)

    return "Neutral 😐"


# ================== DATABASE ==================
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    # Chat history table
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT,
            bot_reply TEXT
        )
    """)

    # Student face registration table
    c.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            face_encoding BLOB NOT NULL,
            registered_at TEXT
        )
    """)

    # Attendance table (Subject-Wise & Biometric)
    c.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            student_name TEXT,
            roll_number TEXT,
            subject TEXT,
            date TEXT,
            time TEXT,
            status TEXT DEFAULT 'Present',
            captured_face BLOB,
            FOREIGN KEY(student_id) REFERENCES students(id)
        )
    """)

    # Notices table
    c.execute("""
        CREATE TABLE IF NOT EXISTS notices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            posted_at TEXT,
            category TEXT DEFAULT 'General'
        )
    """)
    try:
        c.execute("ALTER TABLE notices ADD COLUMN category TEXT DEFAULT 'General'")
    except sqlite3.OperationalError:
        pass
    try:
        c.execute("ALTER TABLE notices ADD COLUMN posted_by TEXT DEFAULT 'admin'")
    except sqlite3.OperationalError:
        pass

    # Materials table
    c.execute("""
        CREATE TABLE IF NOT EXISTS materials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            type TEXT NOT NULL,
            filename TEXT NOT NULL,
            uploaded_at TEXT
        )
    """)

    # Secure Admins table
    c.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)

    # Events Table
    c.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            event_date TEXT,
            color TEXT DEFAULT 'primary'
        )
    """)

    # Academic Tasks (Assignments & Exams)
    c.execute("""
        CREATE TABLE IF NOT EXISTS academic_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            subject TEXT NOT NULL,
            task_type TEXT DEFAULT 'Assignment',
            due_date TEXT NOT NULL,
            description TEXT,
            created_at TEXT,
            posted_by TEXT DEFAULT 'admin'
        )
    """)
    try:
        c.execute("ALTER TABLE academic_tasks ADD COLUMN posted_by TEXT DEFAULT 'admin'")
    except sqlite3.OperationalError:
        pass

    # Student Task Submissions
    c.execute("""
        CREATE TABLE IF NOT EXISTS task_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL,
            roll_number TEXT NOT NULL,
            status TEXT DEFAULT 'Submitted',
            submitted_at TEXT,
            UNIQUE(task_id, roll_number)
        )
    """)

    # Internal Marks & Saved GPA/CGPA Records
    c.execute("""
        CREATE TABLE IF NOT EXISTS academic_marks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            semester TEXT NOT NULL,
            subject TEXT NOT NULL,
            internal_score REAL DEFAULT 0,
            max_score REAL DEFAULT 50,
            grade TEXT NOT NULL,
            credits REAL DEFAULT 3,
            updated_at TEXT
        )
    """)

    # Leave & On-Duty (OD) Requests
    c.execute("""
        CREATE TABLE IF NOT EXISTS leave_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            student_name TEXT NOT NULL,
            request_type TEXT DEFAULT 'Leave',
            from_date TEXT NOT NULL,
            to_date TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT DEFAULT 'Pending',
            created_at TEXT
        )
    """)

    # Seed sample academic tasks if empty
    c.execute("SELECT COUNT(*) FROM academic_tasks")
    if c.fetchone()[0] == 0:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sample_tasks = [
            ("Unit 3 Mini Project Report", "Python Programming", "Assignment", "2026-12-30", "Submit PDF report with source code.", now_str),
            ("Trees & Graphs Lab Record", "Data Structures", "Assignment", "2027-01-04", "Complete all 5 lab exercises.", now_str),
            ("Internal Assessment - II", "Machine Learning", "Exam", "2027-01-08", "Covers Units 3 and 4 (Regression & SVM).", now_str),
            ("Cloud Architecture Case Study", "Cloud Computing", "Assignment", "2027-01-12", "AWS vs GCP deployment comparison.", now_str),
        ]
        c.executemany(
            "INSERT INTO academic_tasks (title, subject, task_type, due_date, description, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            sample_tasks,
        )

    # Bonafide & Certificate Requests
    c.execute("""
        CREATE TABLE IF NOT EXISTS certificates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            student_name TEXT NOT NULL,
            cert_type TEXT NOT NULL,
            purpose TEXT NOT NULL,
            department TEXT DEFAULT 'B.E. CSE',
            academic_year TEXT DEFAULT '2026-2027',
            status TEXT DEFAULT 'Pending',
            issued_code TEXT,
            created_at TEXT
        )
    """)

    # Grievance Redressal & Student Feedback
    c.execute("""
        CREATE TABLE IF NOT EXISTS grievances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            category TEXT NOT NULL,
            subject TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT DEFAULT 'Open',
            admin_reply TEXT DEFAULT '',
            created_at TEXT
        )
    """)

    # Student Mentoring & Counseling Logs
    c.execute("""
        CREATE TABLE IF NOT EXISTS mentoring_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            mentor_name TEXT NOT NULL,
            meeting_date TEXT NOT NULL,
            notes TEXT NOT NULL,
            action_plan TEXT DEFAULT '',
            created_at TEXT
        )
    """)

    # Fee & Dues Status Tracker
    c.execute("""
        CREATE TABLE IF NOT EXISTS fee_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            fee_type TEXT NOT NULL,
            amount REAL NOT NULL,
            due_date TEXT NOT NULL,
            status TEXT DEFAULT 'Pending',
            receipt_no TEXT DEFAULT '',
            updated_at TEXT
        )
    """)

    # Exam Cell & Hall Ticket Schedule
    c.execute("""
        CREATE TABLE IF NOT EXISTS exam_schedules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            course_code TEXT NOT NULL,
            subject TEXT NOT NULL,
            exam_date TEXT NOT NULL,
            session_time TEXT NOT NULL,
            hall_no TEXT NOT NULL,
            seat_prefix TEXT DEFAULT 'VHT'
        )
    """)
    c.execute("SELECT COUNT(*) FROM exam_schedules")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO exam_schedules (course_code, subject, exam_date, session_time, hall_no, seat_prefix) VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("CS3501", "Compiler Design", "2027-01-18", "10:00 AM - 01:00 PM", "Block A - Hall 102", "A102"),
                ("CS3591", "Computer Networks", "2027-01-20", "10:00 AM - 01:00 PM", "Block A - Hall 105", "A105"),
                ("AD3501", "Deep Learning", "2027-01-22", "02:00 PM - 05:00 PM", "Block B - Hall 204", "B204"),
            ],
        )

    # AICTE IDEA Lab Equipment & Slot Bookings
    c.execute("""
        CREATE TABLE IF NOT EXISTS idealab_bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            equipment TEXT NOT NULL,
            project_title TEXT NOT NULL,
            booking_date TEXT NOT NULL,
            time_slot TEXT NOT NULL,
            status TEXT DEFAULT 'Pending',
            created_at TEXT
        )
    """)

    # Course / Elective Enrollments
    c.execute("""
        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            course_code TEXT NOT NULL,
            course_name TEXT NOT NULL,
            course_type TEXT DEFAULT 'Elective',
            credits REAL DEFAULT 3,
            enrolled_at TEXT,
            UNIQUE(roll_number, course_code)
        )
    """)

    # Extended Student Profile Details
    c.execute("""
        CREATE TABLE IF NOT EXISTS student_profiles (
            roll_number TEXT PRIMARY KEY,
            email TEXT DEFAULT '',
            phone TEXT DEFAULT '',
            department TEXT DEFAULT 'B.E. Computer Science & Engineering',
            batch TEXT DEFAULT '2023 - 2027',
            semester TEXT DEFAULT 'Sem 5',
            section TEXT DEFAULT 'A',
            mentor_name TEXT DEFAULT 'Dr. K. Priya',
            dob TEXT DEFAULT '',
            address TEXT DEFAULT '',
            updated_at TEXT
        )
    """)

    # My Curriculum (CBCS Syllabus Matrix)
    c.execute("""
        CREATE TABLE IF NOT EXISTS curriculum_courses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            semester INTEGER NOT NULL,
            course_code TEXT NOT NULL,
            course_title TEXT NOT NULL,
            category TEXT NOT NULL,
            ltp TEXT DEFAULT '3-0-0',
            credits REAL NOT NULL,
            syllabus_summary TEXT DEFAULT ''
        )
    """)
    c.execute("SELECT COUNT(*) FROM curriculum_courses")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO curriculum_courses (semester, course_code, course_title, category, ltp, credits, syllabus_summary) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "HS3151", "Professional English - I", "HS", "3-0-0", 3, "Listening, speaking, technical reading & formal writing."),
                (1, "MA3151", "Matrices and Calculus", "BS", "3-1-0", 4, "Eigenvalues, differential calculus, multivariable integration."),
                (1, "GE3151", "Problem Solving and Python Programming", "ES", "3-0-0", 3, "Algorithms, control flow, functions, lists, files & modules."),
                (2, "CS3251", "Programming in C", "PC", "3-0-0", 3, "Pointers, structures, dynamic memory, file handling."),
                (2, "BE3251", "Basic Electrical and Electronics Engineering", "ES", "3-0-0", 3, "DC/AC circuits, transformers, semiconductor devices."),
                (3, "CS3351", "Digital Principles and Computer Organization", "PC", "3-0-2", 4, "Combinational/sequential logic, CPU pipelining, memory."),
                (3, "CS3301", "Data Structures", "PC", "3-0-0", 3, "Linked lists, stacks, queues, trees, graphs, hashing."),
                (4, "CS3452", "Theory of Computation", "PC", "3-0-0", 3, "Finite automata, context-free grammars, Turing machines."),
                (4, "CS3491", "Artificial Intelligence and Machine Learning", "PC", "3-0-2", 4, "Search, Bayes nets, supervised/unsupervised learning."),
                (5, "CS3501", "Compiler Design", "PC", "3-0-2", 4, "Lexical analysis, parsing, syntax-directed translation, code gen."),
                (5, "CS3591", "Computer Networks", "PC", "3-0-2", 4, "OSI/TCP-IP, routing, congestion control, application protocols."),
                (5, "AD3501", "Deep Learning & Generative AI", "PE", "3-0-0", 3, "CNNs, RNNs, Transformers, attention & diffusion models."),
                (6, "CCS336", "Cloud Services Management", "PE", "3-0-0", 3, "Cloud architecture, IaaS/PaaS/SaaS, containers, billing."),
                (6, "OIT351", "Full Stack Web Development", "OE", "3-0-0", 3, "REST APIs, frontend frameworks, SQL/NoSQL, deployment."),
                (7, "GE3791", "Human Values and Ethics", "HS", "2-0-0", 2, "Engineering ethics, civic responsibility, sustainable tech."),
                (8, "CS3811", "Project Work / Internship", "EEC", "0-0-20", 10, "Capstone industry/research project & viva-voce."),
            ],
        )

    # Practice Quiz Attempts
    c.execute("""
        CREATE TABLE IF NOT EXISTS quiz_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            subject TEXT NOT NULL,
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            attempted_at TEXT
        )
    """)

    # Academic Calendar & Semester Planner
    c.execute("""
        CREATE TABLE IF NOT EXISTS academic_calendar (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_date TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT DEFAULT ''
        )
    """)
    c.execute("SELECT COUNT(*) FROM academic_calendar")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO academic_calendar (event_date, title, category, description) VALUES (?, ?, ?, ?)",
            [
                ("2026-12-28", "Semester Reopening & Course Registration", "Academic", "CBCS elective enrollment window opens."),
                ("2027-01-08", "Internal Assessment - I", "Exam", "Covers Units 1 & 2 across all theory courses."),
                ("2027-01-14", "Pongal Holidays", "Holiday", "College closed for Pongal festival."),
                ("2027-01-26", "Republic Day", "Holiday", "National Holiday."),
                ("2027-02-12", "Mini Project Review - I", "Project", "Abstract & architecture review with mentors."),
                ("2027-03-02", "Model Practical Examinations", "Exam", "Lab assessment prior to University Exams."),
            ],
        )

    # Digital Library Books & Issues
    c.execute("""
        CREATE TABLE IF NOT EXISTS library_books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            isbn TEXT NOT NULL,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            category TEXT NOT NULL,
            available_copies INTEGER DEFAULT 5
        )
    """)
    c.execute("SELECT COUNT(*) FROM library_books")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO library_books (isbn, title, author, category, available_copies) VALUES (?, ?, ?, ?, ?)",
            [
                ("978-0132350884", "Clean Code", "Robert C. Martin", "Software Engineering", 4),
                ("978-0262033848", "Introduction to Algorithms", "Cormen, Leiserson, Rivest", "Algorithms", 6),
                ("978-1492032649", "Hands-On Machine Learning", "Aurelien Geron", "AI & ML", 3),
                ("978-0133594140", "Computer Networking", "Kurose & Ross", "Networks", 5),
                ("978-1449373320", "Designing Data-Intensive Applications", "Martin Kleppmann", "Systems", 2),
            ],
        )

    c.execute("""
        CREATE TABLE IF NOT EXISTS book_issues (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id INTEGER NOT NULL,
            roll_number TEXT NOT NULL,
            book_title TEXT NOT NULL,
            issue_date TEXT NOT NULL,
            due_date TEXT NOT NULL,
            status TEXT DEFAULT 'Issued'
        )
    """)

    # Final Year Project & Internship Tracker
    c.execute("""
        CREATE TABLE IF NOT EXISTS student_projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            project_type TEXT DEFAULT 'Capstone Project',
            title TEXT NOT NULL,
            guide_name TEXT NOT NULL,
            milestone TEXT NOT NULL,
            status TEXT DEFAULT 'In Progress',
            updated_at TEXT
        )
    """)

    # Scholarship & Hostel / Bus Pass Portal
    c.execute("""
        CREATE TABLE IF NOT EXISTS campus_passes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            pass_type TEXT NOT NULL,
            details TEXT NOT NULL,
            status TEXT DEFAULT 'Approved',
            pass_code TEXT NOT NULL,
            created_at TEXT
        )
    """)

    # Alumni Mentorship & Referral Requests
    c.execute("""
        CREATE TABLE IF NOT EXISTS alumni_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            alumni_name TEXT NOT NULL,
            company TEXT NOT NULL,
            topic TEXT NOT NULL,
            status TEXT DEFAULT 'Requested',
            created_at TEXT
        )
    """)

    # Hostel & Mess Maintenance Requests
    c.execute("""
        CREATE TABLE IF NOT EXISTS hostel_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            block_room TEXT NOT NULL,
            issue_type TEXT NOT NULL,
            details TEXT NOT NULL,
            status TEXT DEFAULT 'Submitted',
            created_at TEXT
        )
    """)

    # Student Club & Extracurricular Memberships
    c.execute("""
        CREATE TABLE IF NOT EXISTS club_memberships (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            club_name TEXT NOT NULL,
            role TEXT DEFAULT 'Member',
            joined_at TEXT,
            UNIQUE(roll_number, club_name)
        )
    """)

    # Lost & Found Portal
    c.execute("""
        CREATE TABLE IF NOT EXISTS lost_found_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            item_type TEXT NOT NULL,
            item_name TEXT NOT NULL,
            location TEXT NOT NULL,
            contact TEXT DEFAULT '',
            status TEXT DEFAULT 'Open',
            created_at TEXT
        )
    """)

    # Sports & Gym Slot Bookings
    c.execute("""
        CREATE TABLE IF NOT EXISTS sports_bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            facility TEXT NOT NULL,
            booking_date TEXT NOT NULL,
            time_slot TEXT NOT NULL,
            status TEXT DEFAULT 'Confirmed',
            created_at TEXT
        )
    """)

    # Revaluation & Arrear Exam Applications
    c.execute("""
        CREATE TABLE IF NOT EXISTS revaluation_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            course_code TEXT NOT NULL,
            req_type TEXT NOT NULL,
            semester TEXT NOT NULL,
            status TEXT DEFAULT 'Submitted',
            created_at TEXT
        )
    """)

    # Campus Placement & Internship Applications
    c.execute("""
        CREATE TABLE IF NOT EXISTS job_applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_number TEXT NOT NULL,
            company TEXT NOT NULL,
            role_title TEXT NOT NULL,
            status TEXT DEFAULT 'Applied',
            applied_at TEXT,
            UNIQUE(roll_number, company, role_title)
        )
    """)

    # Insert default active admin user if one doesn't exist
    c.execute("SELECT id FROM admins WHERE username = ?", ("admin",))
    if not c.fetchone():
        c.execute("INSERT INTO admins (username, password_hash) VALUES (?, ?)", 
                  ("admin", generate_password_hash("admin")))

    conn.commit()
    conn.close()

# ================== NOTICES ROUTES ==================
@app.route("/get_notices")
def get_notices():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT content, posted_at, category, COALESCE(posted_by, 'admin') FROM notices ORDER BY id DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    return jsonify([{"content": r[0], "date": r[1], "category": r[2], "posted_by": r[3]} for r in rows])

@app.route("/post_notice", methods=["POST"])
@faculty_or_admin_required
def post_notice():
    content = request.json.get("content")
    category = request.json.get("category", "General")
    if not content:
        return jsonify({"success": False})
    posted_by = session.get("faculty_id") if session.get("faculty_logged_in") else session.get("admin_user", "admin")
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("INSERT INTO notices (content, posted_at, category, posted_by) VALUES (?, ?, ?, ?)",
              (content, datetime.now().strftime("%Y-%m-%d %H:%M"), category, posted_by))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "posted_by": posted_by})
    return jsonify({"success": True})


# ================== EVENT MANAGEMENT ==================
@app.route("/get_events")
def get_events():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT title, description, event_date, color FROM events ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return jsonify([{"title": r[0], "description": r[1], "date": r[2], "color": r[3]} for r in rows])

@app.route("/post_event", methods=["POST"])
@login_required
def post_event():
    data = request.json
    title = data.get("title")
    desc = data.get("description")
    date = data.get("event_date")
    color = data.get("color", "primary")
    
    if not title or not desc:
        return jsonify({"success": False})
        
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("INSERT INTO events (title, description, event_date, color) VALUES (?, ?, ?, ?)", 
              (title, desc, date, color))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


# ================== HOME ==================
@app.route("/")
def home():
    return render_template("index.html")


# ================== ATTENDANCE PAGES ==================
@app.route("/register")
@login_required
def register_page():
    return render_template("register.html")


@app.route("/attendance")
def attendance_page():
    return render_template("attendance.html")


@app.route("/report")
@login_required
def report_page():
    return render_template("report.html")


# ================== EXTRA FEATURES ==================
@app.route("/gpa")
def gpa_page():
    return render_template("gpa.html")

@app.route("/student_view")
def student_view_page():
    return render_template("student_profile.html")

@app.route("/placement")
def placement_page():
    return render_template("placement.html")

@app.route("/support")
def support_page():
    return render_template("support.html")

@app.route("/events")
def events_page():
    return render_template("events.html")

@app.route("/materials")
def materials_page():
    return render_template("materials.html")


# ================== FILE MANAGEMENT & MATERIALS ==================

@app.route("/upload_material", methods=["POST"])
@login_required
def upload_material():
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file uploaded."})
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No selected file."})
        
    title = request.form.get("title", "Untitled Material")
    doc_type = request.form.get("type", "Notes")
    filename = secure_filename(file.filename)  # type: ignore
    
    file.save(os.path.join(app.config["UPLOAD_FOLDER"], filename))
    
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("INSERT INTO materials (title, type, filename, uploaded_at) VALUES (?, ?, ?, ?)",
              (title, doc_type, filename, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()
    
    return jsonify({"success": True})

@app.route("/get_materials")
def get_materials():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, title, type, filename, uploaded_at FROM materials ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return jsonify([{"id":r[0], "title":r[1], "type":r[2], "filename":r[3], "date":r[4]} for r in rows])


# ================== AI PLACEMENT TOOLS (MOCK) ==================
import random
import time

INTERVIEW_QUESTIONS = [
    {"role": "Software Engineer", "question": "Can you explain the difference between a process and a thread?", "type": "Technical"},
    {"role": "Software Engineer", "question": "How do you handle a situation where you disagree with a senior developer's architectural design?", "type": "Behavioral"},
    {"role": "Data Scientist", "question": "Explain the curse of dimensionality and how you overcome it.", "type": "Technical"},
    {"role": "General", "question": "Tell me about a time you had to learn a new technology under a tight deadline.", "type": "Behavioral"},
    {"role": "Cybersecurity", "question": "What is Cross-Site Scripting (XSS) and how do you mitigate it?", "type": "Technical"},
    {"role": "General", "question": "Where do you see yourself in 5 years?", "type": "HR Phase"}
]

@app.route("/get_interview_question")
def get_interview_question():
    role = request.args.get("role", "Software Engineer")
    q = random.choice(INTERVIEW_QUESTIONS)
    return jsonify(q)

@app.route("/analyze_resume", methods=["POST"])
def analyze_resume():
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file uploaded."})
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No selected file."})
        
    # Simulate AI processing time
    time.sleep(1.5)
    
    # Generate simulated AI stats
    ats_score = random.randint(65, 95)
    skills = ["Python", "JavaScript", "Problem Solving", "React", "Cloud Architecture", "SQL"]
    missing = ["CI/CD pipelines", "Docker", "Unit Testing", "System Design"]
    
    analysis = {
        "ats_score": ats_score,
        "formatting_score": random.randint(70, 95),
        "keyword_match": random.randint(50, 90),
        "detected_skills": random.sample(skills, 3),
        "suggested_additions": random.sample(missing, 2),
        "tips": "Your resume formatting is clean but try adding more quantifiable achievements. Use the XYZ formula (Accomplished [X] as measured by [Y], by doing [Z])."
    }
    
    return jsonify({"success": True, "analysis": analysis})


# ================== CHATBOT DATA ==================
SUGGESTIONS = ["Timetable", "Exam Schedule", "Bonafide", "IDEA Lab", "Placements", "Hostel"]

RESPONSES = {
    # Greetings
    "hi": "👋 Hi! Welcome to VEL TECH HIGH TECH College Academic Helpdesk.",
    "hello": "👋 Hello! This is VEL TECH HIGH TECH College AI Academic Assistant.",
    "hey": "😊 Hey! How can I help you with VEL TECH HIGH TECH College today?",
    "bye": "👋 Goodbye! Feel free to come back for more info about VEL TECH HIGH TECH College.",
    "how are you": "😊 I’m doing great and ready to help you with VEL TECH HIGH TECH College info.",

    # College Info
    "college": "🏫 VEL TECH HIGH TECH College of Engineering and Technology, Chennai – NAAC A+ accredited, affiliated to Anna University.",
    "vision": "🎯 Vision: To empower students with innovative education and real-world exposure.",
    "mission": "🚀 Mission: To deliver excellence in education, ethics, and employability.",
    "principal": "👨‍🏫 Principal: Dr.E.Kamalanaban, Ph.D., with 28 years of experience.",
    "chairman": "👔 Chairman: Col.Prof.Dr.Vel.Shri.R.Rangarajan.",
    "established": "📅 Established in 2002 in Aavadi, Chennai.",
    "code": "🆔 Anna University College Code is 2710.",
    "accreditation": "🏆 Accredited by NAAC A+ and NBA for major departments.",

    # Academics
    "academic": "📚 VEL TECH maintains high academic standards with continuous assessment and mentoring.",
    "attendance": "🕒 Minimum 75% attendance is required for semester exams.",
    "semester": "🗓️ The college follows the Anna University CBCS semester system.",
    "exam": "📝 End semester exams are conducted by Anna University. Result on COE portal.",
    "internal": "📊 Internal marks are based on cycle tests, assignments, and lab work.",
    "mentoring": "👩‍🏫 Each student is assigned a mentor for academic and personal support.",

    # Placements
    "placement": "💼 92% placement rate with top recruiters like TCS, Infosys, Wipro, and Zoho.",
    "package": "💰 Average salary package is around ₹4 LPA, with the highest exceeding ₹10 LPA.",
    "training": "🧠 Placement training (aptitude & soft skills) starts from the 2nd year.",

    # Courses
    "course": "🎓 UG & PG programs available: CSE, AI & DS, IT, ECE, EEE, MECH, CIVIL, MBA, MCA.",
    "cse": "💻 Computer Science & Engineering focuses on AI, Data Science, and Software Development.",
    "ai": "🤖 Artificial Intelligence & Data Science focuses on ML, Deep Learning, and Analytics.",

    # Facilities
    "library": "📚 Central Library open from 8:00 AM to 8:00 PM with huge digital resources.",
    "hostel": "🏠 Separate hostels for boys and girls with Wi-Fi, mess, and 24/7 security.",
    "transport": "🚌 College buses cover all major areas of Chennai and suburbs.",
    "wifi": "🌐 High-speed Wi-Fi available across the campus.",
    "canteen": "🍽️ Hygienic canteen serving healthy food for students.",

    # Discipline
    "discipline": "⚖️ Strict discipline is maintained. Uniform and ID cards are mandatory.",
    "ragging": "🚫 Ragging is strictly prohibited as per UGC norms.",

    # Admissions
    "admission": "📥 Admissions available via Anna University (TNEA) counselling and management quota.",
    "eligibility": "🎓 Eligibility criteria follow Anna University and AICTE norms.",
    "scholarship": "🎓 Government and merit-based scholarships are supported.",

    "default": "🤖 Sorry, I didn’t get that. Try asking about courses, faculty, placements, or admissions!"
}

# ================== CHATBOT LOGIC ==================
def chatbot_logic(user_message):
    user_message = user_message.lower().strip()
    emotion = detect_emotion(user_message)
    
    # Check for dynamic inquiries
    if "time is it" in user_message or "current time" in user_message:
        return f"🕒 The current time is {datetime.now().strftime('%I:%M %p')}."
    if "what is the date" in user_message or "today's date" in user_message:
        return f"📅 Today is {datetime.now().strftime('%B %d, %Y')}."

    # Check for academic keywords
    reply = None
    for key, response in RESPONSES.items():
        if key in user_message:
            reply = response
            break
    
    # Logic Fix: Combine emotion and academic reply
    if reply:
        if emotion != "Neutral 😐":
            return f"🧠 Detected Emotion: {emotion}\n\n{reply}"
        return reply
    
    if emotion != "Neutral 😐":
        return f"🧠 Detected Emotion: {emotion}"

    if any(k in user_message for k in ["timetable", "schedule", "current class", "period"]):
        now_hm = datetime.now().strftime("%H:%M")
        active = next((f"{s} ({w['start']}-{w['end']})" for s, w in TIMETABLE.items() if w["start"] <= now_hm <= w["end"]), None)
        if active:
            return f"🕒 Active Class Now: {active}. View full schedule at /academics?tab=timetable."
        return "🕒 No class is currently in session. View full daily schedule at /academics?tab=timetable."

    if any(k in user_message for k in ["bonafide", "certificate", "tc"]):
        return "📜 You can request Bonafide, Fee Structure, or Course Completion certificates at /egov?tab=certs."

    if any(k in user_message for k in ["idea lab", "3d printer", "laser", "prototype"]):
        return "🤖 Book AICTE IDEA Lab equipment (3D Printer, Laser Cutter, AI Workstation) at /egov?tab=idealab."

    if any(k in user_message for k in ["hall ticket", "exam schedule", "seating"]):
        return "🪪 View your End-Semester Exam Schedule and download your printable Hall Ticket at /egov?tab=exams."

    if any(k in user_message for k in ["leave", "on-duty", "od request"]):
        return "📅 Apply for Leave or On-Duty (OD) and track approvals at /academics?tab=leave."

    if any(k in user_message for k in ["fee", "dues", "receipt", "payment"]):
        return "💳 Check your pending tuition/exam dues and download receipts at /egov?tab=fees."

    if any(k in user_message for k in ["id card", "digital id"]):
        return "🪪 View and print your VELAI Digital Student ID Card at /egov?tab=idcard."

    return RESPONSES["default"]

@app.route("/get_suggestions")
def get_suggestions():
    return jsonify(SUGGESTIONS)


@app.route("/api/notice/<int:notice_id>", methods=["DELETE"])
@faculty_or_admin_required
def delete_notice(notice_id):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if session.get("logged_in"):
        c.execute("DELETE FROM notices WHERE id = ?", (notice_id,))
    else:
        fid = session.get("faculty_id")
        c.execute("DELETE FROM notices WHERE id = ? AND posted_by = ?", (notice_id, fid))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


# ================== TEXT CHAT ==================
@app.route("/get_response", methods=["POST"])
def get_response():
    user_message = request.json.get("message", "")
    bot_reply = chatbot_logic(user_message)

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO messages (user_message, bot_reply) VALUES (?, ?)",
        (user_message, bot_reply)
    )
    conn.commit()
    conn.close()

    return jsonify({"reply": bot_reply})


# ================== CHAT HISTORY ==================
@app.route("/get_chat_history")
def get_chat_history():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT user_message, bot_reply FROM messages ORDER BY id DESC LIMIT 20")
    rows = c.fetchall()
    conn.close()
    
    # Return in reverse order (oldest first for display)
    history = [{"user": r[0], "bot": r[1]} for r in reversed(rows)]
    return jsonify(history)


# ================== DASHBOARD STATS ==================
@app.route("/get_stats")
def get_stats():
    today = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    
    c.execute("SELECT COUNT(*) FROM students")
    total_students = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today,))
    present_today = c.fetchone()[0]
    
    conn.close()
    
    return jsonify({
        "total_students": total_students,
        "present_today": present_today,
        "absent_today": max(0, total_students - present_today)
    })


@app.route("/bulk_register", methods=["POST"])
@login_required
def bulk_register():
    data = request.json.get("students", [])
    if not data:
        return jsonify({"success": False, "message": "No student data provided."})
    
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    
    count = 0
    for s in data:
        name = s.get("name")
        roll = s.get("roll")
        if name and roll:
            # Check if exists
            c.execute("SELECT id FROM students WHERE roll_number = ?", (roll,))
            if not c.fetchone():
                c.execute("INSERT INTO students (name, roll_number) VALUES (?, ?)", (name, roll))
                count += 1  # type: ignore
    
    conn.commit()
    conn.close()
    return jsonify({"success": True, "message": f"Successfully imported {count} students."})

@app.route("/api/students")
@login_required
def api_students():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, name, roll_number, registered_at FROM students ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return jsonify([{"id": r[0], "name": r[1], "roll_number": r[2], "registered_at": r[3]} for r in rows])

@app.route("/api/delete_student/<int:student_id>", methods=["DELETE"])
@login_required
def api_delete_student(student_id):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
    c.execute("DELETE FROM students WHERE id = ?", (student_id,))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "message": "Student deleted successfully."})



# ================== VOICE CHAT ==================
@app.route("/voice_chat", methods=["POST"])
def voice_chat():
    user_message = request.json.get("message", "")
    bot_reply = chatbot_logic(user_message)
    return jsonify({"reply": bot_reply})


# ================== ATTENDANCE API ==================
def decode_base64_image(data_url):
    """Decode a data URL into an OpenCV BGR image and its base64 payload, or (None, None)."""
    if not data_url or "," not in data_url:
        return None, None
    _, encoded_b64 = data_url.split(",", 1)
    if not encoded_b64:
        return None, None
    image_bytes = base64.b64decode(encoded_b64)
    if not image_bytes:
        return None, None
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    return img, encoded_b64


@app.route("/register_student", methods=["POST"])
def register_student():
    try:
        data = request.json
        name = data.get("name")
        roll = data.get("roll")
        image_data = data.get("image")

        if not name or not roll or not image_data:
            return jsonify({"success": False, "message": "Missing name, roll number, or image."})

        # Decode base64 image
        img, _ = decode_base64_image(image_data)
        if img is None:
            return jsonify({"success": False, "message": "Invalid or empty camera frame. Please wait for the camera and try again."})

        if USE_FACE_RECOGNITION:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_img)
            if not face_locations:
                return jsonify({"success": False, "message": "No face detected. Please try again."})
            face_encodings = face_recognition.face_encodings(rgb_img, face_locations)
            encoding_to_save = face_encodings[0]
        else:
            # OpenCV Fallback Detection
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Try detection with multiple settings for sensitivity
            # Setting 1: Standard
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            
            # Setting 2: If failed, try with equalization and more sensitivity
            if len(faces) == 0:
                gray_eq = cv2.equalizeHist(gray)
                faces = face_cascade.detectMultiScale(gray_eq, 1.05, 3, minSize=(80, 80))
                if len(faces) > 0:
                    gray = gray_eq
            
            if len(faces) == 0:
                return jsonify({"success": False, "message": "No face detected. Please ensure you are in a well-lit area and looking directly at the camera."})
            
            # Take the largest face found
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            # Resize to standard size
            encoding_to_save = cv2.resize(face_roi, (150, 150))

        encoding_blob = pickle.dumps(encoding_to_save)

        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        try:
            c.execute(
                "INSERT INTO students (name, roll_number, face_encoding, registered_at) VALUES (?, ?, ?, ?)",
                (name, roll, encoding_blob, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
            conn.commit()
            return jsonify({"success": True, "message": f"Successfully registered {name}!"})
        except sqlite3.IntegrityError:
            return jsonify({"success": False, "message": "Roll number already registered."})
        finally:
            conn.close()

    except Exception as e:
        print(f"Error in registration: {e}")
        return jsonify({"success": False, "message": "Error during registration. Check lighting."})


@app.route("/mark_attendance", methods=["POST"])
def mark_attendance():
    try:
        data = request.json
        encoded = data.get("image")
        selected_subject = data.get("subject", "Overall Attendance")

        # 🕒 Check Time Window FIRST
        is_valid, time_msg = is_within_time_window(selected_subject)
        if not is_valid:
            return jsonify({"success": False, "message": time_msg})

        if not encoded:
            return jsonify({"success": False, "message": "No image data received."})

        # Decode base64 image
        img, encoded_base64 = decode_base64_image(encoded)
        if img is None:
            return jsonify({"success": False, "message": "Invalid or empty camera frame. Please wait for the camera and try again."})

        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute("SELECT id, name, roll_number, face_encoding FROM students")
        known_students = c.fetchall()
        conn.close()

        if not known_students:
            return jsonify({"success": False, "message": "Database empty. Please register first."})

        if USE_FACE_RECOGNITION:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_img)
            if not face_locations:
                return jsonify({"success": False, "message": "Face not detected clearly."})
            current_encodings = face_recognition.face_encodings(rgb_img, face_locations)
            
            known_encodings = [pickle.loads(s[3]) for s in known_students]
            
            for current_encoding in current_encodings:
                matches = face_recognition.compare_faces(known_encodings, current_encoding, tolerance=0.6)
                if True in matches:
                    match_index = matches.index(True)
                    return record_attendance(known_students[match_index], encoded_base64, selected_subject)
        else:
            # Enhanced OpenCV Fallback Matching
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Multi-pass detection sensitivity
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            if len(faces) == 0:
                gray_eq = cv2.equalizeHist(gray)
                faces = face_cascade.detectMultiScale(gray_eq, 1.05, 3, minSize=(80, 80))
                if len(faces) > 0:
                    gray = gray_eq

            if len(faces) == 0:
                return jsonify({"success": False, "message": "Face not found. Keep steady and ensure sufficient lighting."})
            
            # Use largest face
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]
            current_face = cv2.resize(gray[y:y+h, x:x+w], (150, 150))

            best_match = None
            max_val = -1 # Higher correlation is better

            for student in known_students:
                stored_face = pickle.loads(student[3])
                
                # Verify it's an image block and not a high-level encoding
                if not isinstance(stored_face, np.ndarray) or stored_face.shape != (150, 150):
                    continue
                
                # Template matching (Correlation)
                res = cv2.matchTemplate(current_face, stored_face, cv2.TM_CCOEFF_NORMED)
                _, val, _, _ = cv2.minMaxLoc(res)
                
                if val > max_val:
                    max_val = val
                    best_match = student

            # Correlation threshold (0.5 to 0.7 is usually good for face patterns)
            if best_match and max_val > 0.65:
                return record_attendance(best_match, encoded_base64, selected_subject)

        return jsonify({"success": False, "message": "Face not matched. Try again or re-register."})

    except Exception as e:
        print(f"Error in attendance scan: {e}")
        return jsonify({"success": False, "message": "System Error. Stabilize the image."})

@app.route("/face_login", methods=["POST"])
def face_login():
    try:
        data = request.json
        encoded = data.get("image")
        if not encoded:
            return jsonify({"success": False, "message": "No image data."})

        img, encoded_base64 = decode_base64_image(encoded)
        if img is None:
            return jsonify({"success": False, "message": "Invalid or empty camera frame. Please ensure your camera is active and try again."})

        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute("SELECT id, name, roll_number, face_encoding FROM students")
        known_students = c.fetchall()
        conn.close()

        if USE_FACE_RECOGNITION:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_img)
            if not face_locations:
                return jsonify({"success": False, "message": "No face detected."})
            current_encodings = face_recognition.face_encodings(rgb_img, face_locations)
            known_encodings = [pickle.loads(s[3]) for s in known_students]
            
            for current_encoding in current_encodings:
                matches = face_recognition.compare_faces(known_encodings, current_encoding, tolerance=0.6)
                if True in matches:
                    match_index = matches.index(True)
                    return jsonify({"success": True, "roll": known_students[match_index][2]})
        else:
            # OpenCV Fallback
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                x, y, w, h = faces[0]
                current_face = cv2.resize(gray[y:y+h, x:x+w], (150, 150))
                best_match = None
                max_val = -1
                for student in known_students:
                    stored_face = pickle.loads(student[3])
                    if not isinstance(stored_face, np.ndarray) or stored_face.shape != (150, 150): continue
                    res = cv2.matchTemplate(current_face, stored_face, cv2.TM_CCOEFF_NORMED)
                    _, val, _, _ = cv2.minMaxLoc(res)
                    if val > max_val:
                        max_val = val
                        best_match = student
                if best_match and max_val > 0.65:
                    return jsonify({"success": True, "roll": best_match[2]})

        return jsonify({"success": False, "message": "Identity not verified. Unrecognized face."})
    except Exception as e:
        return jsonify({"success": False, "message": f"System Error: {str(e)}"})

def record_attendance(student_data, image_b64, subject):
    student_id, name, roll, _ = student_data
    today = datetime.now().strftime("%Y-%m-%d")
    
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    # Updated: Check if already present FOR THIS SUBJECT today
    c.execute("SELECT id FROM attendance WHERE student_id = ? AND date = ? AND subject = ?", (student_id, today, subject))
    if c.fetchone():
        conn.close()
        return jsonify({"success": False, "message": f"Already marked for {subject}."})

    now = datetime.now()
    c.execute(
        "INSERT INTO attendance (student_id, student_name, roll_number, subject, date, time, captured_face) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (student_id, name, roll, subject, today, now.strftime("%H:%M:%S"), image_b64)
    )
    conn.commit()
    conn.close()
    return jsonify({
        "success": True, 
        "message": f"Welcome {name}! Attendance for {subject} recorded.",
        "student_name": name
    })


@app.route("/get_attendance")
def get_attendance():
    date = request.args.get("date")
    if not date:
        date = datetime.now().strftime("%Y-%m-%d")

    subject_filter = request.args.get("subject")

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    
    # 1. Total unique class days so far (Global)
    c.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_class_days = c.fetchone()[0] or 1 
    
    # 2. Get all registered students
    c.execute("SELECT id, name, roll_number FROM students")
    all_students = c.fetchall()
    
    # 3. Get total present count for ALL time per student
    c.execute("SELECT student_id, COUNT(DISTINCT date) FROM attendance GROUP BY student_id")
    all_time_present = {row[0]: row[1] for row in c.fetchall()}

    # 4. Get present students for THIS specific date and potentially THIS subject
    if subject_filter:
        c.execute("SELECT student_id, time, captured_face, subject FROM attendance WHERE date = ? AND subject = ?", (date, subject_filter))
    else:
        c.execute("SELECT student_id, time, captured_face, subject FROM attendance WHERE date = ?", (date,))
    
    present_rows = c.fetchall()
    
    present_data = {}
    for row in present_rows:
        sid, time, face, subject = row
        face_str = face.decode('utf-8') if (face and isinstance(face, bytes)) else face
        if sid not in present_data: present_data[sid] = []
        present_data[sid].append({"time": time, "face": face_str, "subject": subject})  # type: ignore
    
    conn.close()

    results = []
    for student_id, name, roll in all_students:
        present_days = all_time_present.get(student_id, 0)
        percentage = round(float((present_days / total_class_days) * 100), 1)  # type: ignore

        if student_id in present_data:
            # We take the record that matches the filter or the most recent
            rec = present_data[student_id][-1]
            results.append({
                "name": name,
                "roll": roll,
                "date": date,
                "time": rec["time"],
                "subject": rec["subject"],
                "status": "Present",
                "face": rec["face"],
                "percentage": percentage
            })
        else:
            results.append({  # type: ignore
                "name": name,
                "roll": roll,
                "date": date,
                "time": "-",
                "subject": subject_filter if subject_filter else "-",
                "status": "Absent",
                "face": None,
                "percentage": percentage
            })
            
    # Sort: Present first, then roll number
    results.sort(key=lambda x: (x["status"] != "Present", x["roll"]))
    
    return jsonify(results)

@app.route("/student_profile/<roll>")
def student_profile(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    
    # Get student info
    c.execute("SELECT id, name FROM students WHERE roll_number = ?", (roll,))
    student = c.fetchone()
    
    if not student:
        conn.close()
        return jsonify({"success": False, "message": "Student not found."})
    
    student_id, name = student
    
    # Get total days class was held (unique dates in attendance table)
    c.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_class_days = c.fetchone()[0] or 1 # Avoid division by zero
    
    # Get student's present days
    c.execute("SELECT date, time FROM attendance WHERE student_id = ? ORDER BY date DESC", (student_id,))
    history = c.fetchall()
    present_days = len(history)
    
    percentage = round(float((present_days / total_class_days) * 100), 1)  # type: ignore
    
    conn.close()
    
    return jsonify({
        "success": True,
        "name": name,
        "roll": roll,
        "percentage": percentage,
        "present_count": present_days,
        "total_days": total_class_days,
        "history": [{"date": h[0], "time": h[1]} for h in history]
    })


# ================== ACADEMIC FEATURES ==================
GRADE_POINTS = {"O": 10, "A+": 9, "A": 8, "B+": 7, "B": 6, "C": 5, "U": 0}

SUBJECT_META = {
    "Overall Attendance": {"faculty": "Class Advisor", "room": "Main Hall"},
    "Python Programming": {"faculty": "Dr. K. Priya", "room": "CS-201"},
    "Data Structures": {"faculty": "Prof. R. Karthik", "room": "CS-202"},
    "Machine Learning": {"faculty": "Dr. S. Anitha", "room": "AI-Lab 1"},
    "Cloud Computing": {"faculty": "Prof. M. Vignesh", "room": "CS-304"},
    "Ethics & Values": {"faculty": "Dr. L. Meenakshi", "room": "LH-105"},
    "Mathematics IV": {"faculty": "Prof. V. Suresh", "room": "LH-108"},
}


@app.route("/academics")
def academics():
    return render_template("academics.html")


@app.route("/api/timetable")
def get_timetable():
    now_hm = datetime.now().strftime("%H:%M")
    schedule = []
    for subject, window in TIMETABLE.items():
        start, end = window["start"], window["end"]
        if start <= now_hm <= end:
            status = "active"
        elif now_hm < start:
            status = "upcoming"
        else:
            status = "completed"
        meta = SUBJECT_META.get(subject, {"faculty": "Faculty", "room": "TBD"})
        schedule.append({
            "subject": subject,
            "start": start,
            "end": end,
            "faculty": meta["faculty"],
            "room": meta["room"],
            "status": status,
        })
    return jsonify({"current_time": now_hm, "schedule": schedule})


@app.route("/api/tasks", methods=["GET", "POST"])
def handle_tasks():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        if not session.get("logged_in") and not session.get("faculty_logged_in"):
            conn.close()
            return jsonify({"success": False, "message": "Faculty or Admin login required."}), 401
        data = request.json or {}
        title = (data.get("title") or "").strip()
        subject = (data.get("subject") or "").strip()
        task_type = (data.get("task_type") or "Assignment").strip()
        due_date = (data.get("due_date") or "").strip()
        description = (data.get("description") or "").strip()
        if not title or not subject or not due_date:
            conn.close()
            return jsonify({"success": False, "message": "Title, subject, and due date are required."})
        posted_by = session.get("faculty_id") if session.get("faculty_logged_in") else session.get("admin_user", "admin")
        c.execute(
            "INSERT INTO academic_tasks (title, subject, task_type, due_date, description, created_at, posted_by) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, subject, task_type, due_date, description, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), posted_by),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{task_type} added."})

    c.execute("SELECT id, title, subject, task_type, due_date, description, created_at FROM academic_tasks ORDER BY due_date ASC")
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0],
            "title": r[1],
            "subject": r[2],
            "task_type": r[3],
            "due_date": r[4],
            "description": r[5] or "",
            "created_at": r[6],
        }
        for r in rows
    ])


@app.route("/api/tasks/<int:task_id>", methods=["DELETE"])
@faculty_or_admin_required
def delete_task(task_id):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("DELETE FROM task_submissions WHERE task_id = ?", (task_id,))
    if session.get("logged_in"):
        c.execute("DELETE FROM academic_tasks WHERE id = ?", (task_id,))
    else:
        fid = session.get("faculty_id")
        c.execute("DELETE FROM academic_tasks WHERE id = ? AND posted_by = ?", (task_id, fid))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/api/task_submissions/<roll>")
def get_task_submissions(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT task_id, status, submitted_at FROM task_submissions WHERE roll_number = ?", (roll,))
    rows = c.fetchall()
    conn.close()
    return jsonify({str(r[0]): {"status": r[1], "submitted_at": r[2]} for r in rows})


@app.route("/api/task_submissions", methods=["POST"])
def submit_task():
    data = request.json or {}
    task_id = data.get("task_id")
    roll = (data.get("roll_number") or "").strip()
    status = (data.get("status") or "Submitted").strip()
    if not task_id or not roll:
        return jsonify({"success": False, "message": "Task ID and roll number are required."})
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO task_submissions (task_id, roll_number, status, submitted_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(task_id, roll_number) DO UPDATE SET status=excluded.status, submitted_at=excluded.submitted_at
        """,
        (task_id, roll, status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": status})


@app.route("/api/marks/<roll>")
def get_marks(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        "SELECT id, semester, subject, internal_score, max_score, grade, credits, updated_at FROM academic_marks WHERE roll_number = ? ORDER BY semester ASC, id ASC",
        (roll,),
    )
    rows = c.fetchall()
    conn.close()

    total_points = 0.0
    total_credits = 0.0
    marks = []
    for r in rows:
        grade = r[5]
        credits = float(r[6] or 0)
        gp = GRADE_POINTS.get(grade, 0)
        total_points += gp * credits
        total_credits += credits
        marks.append({
            "id": r[0],
            "semester": r[1],
            "subject": r[2],
            "internal_score": r[3],
            "max_score": r[4],
            "grade": grade,
            "credits": credits,
            "updated_at": r[7],
        })

    cgpa = round(total_points / total_credits, 2) if total_credits > 0 else 0.0
    return jsonify({"roll_number": roll, "cgpa": cgpa, "total_credits": total_credits, "marks": marks})


@app.route("/api/marks", methods=["POST"])
def save_mark():
    data = request.json or {}
    roll = (data.get("roll_number") or "").strip()
    semester = (data.get("semester") or "Sem 1").strip()
    subject = (data.get("subject") or "").strip()
    grade = (data.get("grade") or "A").strip()
    try:
        internal_score = float(data.get("internal_score", 0))
        max_score = float(data.get("max_score", 50))
        credits = float(data.get("credits", 3))
    except (TypeError, ValueError):
        return jsonify({"success": False, "message": "Invalid numeric score or credits."})

    if not roll or not subject:
        return jsonify({"success": False, "message": "Roll number and subject are required."})

    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO academic_marks (roll_number, semester, subject, internal_score, max_score, grade, credits, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (roll, semester, subject, internal_score, max_score, grade, credits, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()
    return jsonify({"success": True, "message": "Academic record saved."})


@app.route("/api/marks/<int:mark_id>", methods=["DELETE"])
def delete_mark(mark_id):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("DELETE FROM academic_marks WHERE id = ?", (mark_id,))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/api/leave_requests", methods=["GET", "POST"])
def handle_leave_requests():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        student_name = (data.get("student_name") or "").strip()
        req_type = (data.get("request_type") or "Leave").strip()
        from_date = (data.get("from_date") or "").strip()
        to_date = (data.get("to_date") or "").strip()
        reason = (data.get("reason") or "").strip()
        if not roll or not from_date or not to_date or not reason:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, dates, and reason are required."})
        if not student_name:
            c.execute("SELECT name FROM students WHERE roll_number = ?", (roll,))
            row = c.fetchone()
            student_name = row[0] if row else roll
        c.execute(
            "INSERT INTO leave_requests (roll_number, student_name, request_type, from_date, to_date, reason, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?)",
            (roll, student_name, req_type, from_date, to_date, reason, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{req_type} request submitted for approval."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, student_name, request_type, from_date, to_date, reason, status, created_at FROM leave_requests WHERE roll_number = ? ORDER BY id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, student_name, request_type, from_date, to_date, reason, status, created_at FROM leave_requests ORDER BY id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0],
            "roll_number": r[1],
            "student_name": r[2],
            "request_type": r[3],
            "from_date": r[4],
            "to_date": r[5],
            "reason": r[6],
            "status": r[7],
            "created_at": r[8],
        }
        for r in rows
    ])


@app.route("/api/leave_requests/<int:req_id>/status", methods=["POST"])
@login_required
def update_leave_status(req_id):
    data = request.json or {}
    status = (data.get("status") or "").strip()
    if status not in ("Approved", "Rejected", "Pending"):
        return jsonify({"success": False, "message": "Invalid status."})
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("UPDATE leave_requests SET status = ? WHERE id = ?", (status, req_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": status})


# ================== VELAI E-GOVERNANCE SERVICES ==================
import uuid as _uuid


@app.route("/egov")
def egov_portal():
    return render_template("egov.html")


@app.route("/bonafide")
def bonafide_page():
    return render_template("bonafide.html")


@app.route("/api/certificates", methods=["GET", "POST"])
def handle_certificates():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        cert_type = (data.get("cert_type") or "Bonafide Certificate").strip()
        purpose = (data.get("purpose") or "").strip()
        department = (data.get("department") or "B.E. CSE").strip()
        academic_year = (data.get("academic_year") or "2026-2027").strip()
        if not roll or not purpose:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and purpose are required."})
        c.execute("SELECT name FROM students WHERE roll_number = ?", (roll,))
        row = c.fetchone()
        student_name = row[0] if row else (data.get("student_name") or roll).strip()
        c.execute(
            "INSERT INTO certificates (roll_number, student_name, cert_type, purpose, department, academic_year, status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?)",
            (roll, student_name, cert_type, purpose, department, academic_year, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{cert_type} request submitted."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, student_name, cert_type, purpose, department, academic_year, status, issued_code, created_at FROM certificates WHERE roll_number = ? ORDER BY id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, student_name, cert_type, purpose, department, academic_year, status, issued_code, created_at FROM certificates ORDER BY id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "roll_number": r[1], "student_name": r[2], "cert_type": r[3],
            "purpose": r[4], "department": r[5], "academic_year": r[6], "status": r[7],
            "issued_code": r[8] or "", "created_at": r[9],
        }
        for r in rows
    ])


@app.route("/api/certificates/<int:cert_id>/status", methods=["POST"])
@login_required
def update_certificate_status(cert_id):
    data = request.json or {}
    status = (data.get("status") or "").strip()
    if status not in ("Approved", "Rejected", "Pending"):
        return jsonify({"success": False, "message": "Invalid status."})
    issued_code = f"VHT-{datetime.now().strftime('%Y')}-{str(_uuid.uuid4())[:6].upper()}" if status == "Approved" else ""
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("UPDATE certificates SET status = ?, issued_code = ? WHERE id = ?", (status, issued_code, cert_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": status, "issued_code": issued_code})


@app.route("/api/grievances", methods=["GET", "POST"])
def handle_grievances():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        category = (data.get("category") or "Academic").strip()
        subject = (data.get("subject") or "").strip()
        description = (data.get("description") or "").strip()
        if not roll or not subject or not description:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, subject, and description are required."})
        c.execute(
            "INSERT INTO grievances (roll_number, category, subject, description, status, created_at) VALUES (?, ?, ?, ?, 'Open', ?)",
            (roll, category, subject, description, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Grievance/Feedback submitted."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, category, subject, description, status, admin_reply, created_at FROM grievances WHERE roll_number = ? ORDER BY id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, category, subject, description, status, admin_reply, created_at FROM grievances ORDER BY id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "roll_number": r[1], "category": r[2], "subject": r[3],
            "description": r[4], "status": r[5], "admin_reply": r[6] or "", "created_at": r[7],
        }
        for r in rows
    ])


@app.route("/api/grievances/<int:g_id>/resolve", methods=["POST"])
@login_required
def resolve_grievance(g_id):
    data = request.json or {}
    status = (data.get("status") or "Resolved").strip()
    admin_reply = (data.get("admin_reply") or "").strip()
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("UPDATE grievances SET status = ?, admin_reply = ? WHERE id = ?", (status, admin_reply, g_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": status})


@app.route("/api/mentoring", methods=["GET", "POST"])
def handle_mentoring():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        if not session.get("logged_in") and not session.get("faculty_logged_in"):
            conn.close()
            return jsonify({"success": False, "message": "Admin/Faculty login required."}), 401
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        default_mentor = session.get("faculty_id") if session.get("faculty_logged_in") else "Dr. K. Priya"
        mentor_name = (data.get("mentor_name") or default_mentor).strip()
        meeting_date = (data.get("meeting_date") or datetime.now().strftime("%Y-%m-%d")).strip()
        notes = (data.get("notes") or "").strip()
        action_plan = (data.get("action_plan") or "").strip()
        if not roll or not notes:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and mentoring notes are required."})
        c.execute(
            "INSERT INTO mentoring_logs (roll_number, mentor_name, meeting_date, notes, action_plan, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (roll, mentor_name, meeting_date, notes, action_plan, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Mentoring log recorded."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, mentor_name, meeting_date, notes, action_plan, created_at FROM mentoring_logs WHERE roll_number = ? ORDER BY meeting_date DESC, id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, mentor_name, meeting_date, notes, action_plan, created_at FROM mentoring_logs ORDER BY meeting_date DESC, id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "roll_number": r[1], "mentor_name": r[2], "meeting_date": r[3],
            "notes": r[4], "action_plan": r[5] or "", "created_at": r[6],
        }
        for r in rows
    ])


@app.route("/api/fees", methods=["GET", "POST"])
def handle_fees():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        if not session.get("logged_in"):
            conn.close()
            return jsonify({"success": False, "message": "Admin login required."}), 401
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        fee_type = (data.get("fee_type") or "Tuition Fee").strip()
        due_date = (data.get("due_date") or "").strip()
        status = (data.get("status") or "Pending").strip()
        try:
            amount = float(data.get("amount", 0))
        except (TypeError, ValueError):
            conn.close()
            return jsonify({"success": False, "message": "Invalid fee amount."})
        if not roll or not due_date:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and due date are required."})
        receipt_no = f"RCPT-{str(_uuid.uuid4())[:6].upper()}" if status == "Paid" else ""
        c.execute(
            "INSERT INTO fee_records (roll_number, fee_type, amount, due_date, status, receipt_no, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (roll, fee_type, amount, due_date, status, receipt_no, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Fee record added."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, fee_type, amount, due_date, status, receipt_no, updated_at FROM fee_records WHERE roll_number = ? ORDER BY id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, fee_type, amount, due_date, status, receipt_no, updated_at FROM fee_records ORDER BY id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "roll_number": r[1], "fee_type": r[2], "amount": r[3],
            "due_date": r[4], "status": r[5], "receipt_no": r[6] or "", "updated_at": r[7],
        }
        for r in rows
    ])


@app.route("/api/fees/<int:fee_id>/pay", methods=["POST"])
def mark_fee_paid(fee_id):
    receipt_no = f"RCPT-{str(_uuid.uuid4())[:6].upper()}"
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute(
        "UPDATE fee_records SET status = 'Paid', receipt_no = ?, updated_at = ? WHERE id = ?",
        (receipt_no, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), fee_id),
    )
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": "Paid", "receipt_no": receipt_no})


@app.route("/api/exams", methods=["GET", "POST"])
def handle_exams():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        if not session.get("logged_in"):
            conn.close()
            return jsonify({"success": False, "message": "Admin login required."}), 401
        data = request.json or {}
        course_code = (data.get("course_code") or "").strip()
        subject = (data.get("subject") or "").strip()
        exam_date = (data.get("exam_date") or "").strip()
        session_time = (data.get("session_time") or "10:00 AM - 01:00 PM").strip()
        hall_no = (data.get("hall_no") or "Block A - Hall 101").strip()
        if not course_code or not subject or not exam_date:
            conn.close()
            return jsonify({"success": False, "message": "Course code, subject, and exam date are required."})
        c.execute(
            "INSERT INTO exam_schedules (course_code, subject, exam_date, session_time, hall_no, seat_prefix) VALUES (?, ?, ?, ?, ?, ?)",
            (course_code, subject, exam_date, session_time, hall_no, hall_no.split()[-1]),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Exam schedule published."})

    c.execute("SELECT id, course_code, subject, exam_date, session_time, hall_no, seat_prefix FROM exam_schedules ORDER BY exam_date ASC")
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "course_code": r[1], "subject": r[2], "exam_date": r[3],
            "session_time": r[4], "hall_no": r[5], "seat_prefix": r[6],
        }
        for r in rows
    ])


@app.route("/api/idealab", methods=["GET", "POST"])
def handle_idealab():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        equipment = (data.get("equipment") or "").strip()
        project_title = (data.get("project_title") or "").strip()
        booking_date = (data.get("booking_date") or "").strip()
        time_slot = (data.get("time_slot") or "10:00 AM - 12:00 PM").strip()
        if not roll or not equipment or not project_title or not booking_date:
            conn.close()
            return jsonify({"success": False, "message": "All IDEA Lab booking fields are required."})
        c.execute(
            "INSERT INTO idealab_bookings (roll_number, equipment, project_title, booking_date, time_slot, status, created_at) VALUES (?, ?, ?, ?, ?, 'Pending', ?)",
            (roll, equipment, project_title, booking_date, time_slot, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "IDEA Lab slot requested."})

    roll_filter = (request.args.get("roll") or "").strip()
    if roll_filter:
        c.execute(
            "SELECT id, roll_number, equipment, project_title, booking_date, time_slot, status, created_at FROM idealab_bookings WHERE roll_number = ? ORDER BY id DESC",
            (roll_filter,),
        )
    else:
        c.execute(
            "SELECT id, roll_number, equipment, project_title, booking_date, time_slot, status, created_at FROM idealab_bookings ORDER BY id DESC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "roll_number": r[1], "equipment": r[2], "project_title": r[3],
            "booking_date": r[4], "time_slot": r[5], "status": r[6], "created_at": r[7],
        }
        for r in rows
    ])


@app.route("/api/idealab/<int:booking_id>/status", methods=["POST"])
@login_required
def update_idealab_status(booking_id):
    data = request.json or {}
    status = (data.get("status") or "").strip()
    if status not in ("Approved", "Rejected", "Pending"):
        return jsonify({"success": False, "message": "Invalid status."})
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("UPDATE idealab_bookings SET status = ? WHERE id = ?", (status, booking_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True, "status": status})


@app.route("/dashboard")
def velai_dashboard():
    return render_template("dashboard.html")


@app.route("/api/dashboard_summary")
def dashboard_summary():
    roll = (request.args.get("roll") or session.get("student_roll") or "").strip()
    conn = sqlite3.connect("database.db")
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM academic_tasks")
    total_tasks = c.fetchone()[0]

    c.execute("SELECT content, category, posted_at FROM notices ORDER BY id DESC LIMIT 4")
    notices = [{"content": r[0], "category": r[1], "posted_at": r[2]} for r in c.fetchall()]

    student_name = "Guest Student"
    attendance_pct = 0.0
    cgpa = 0.0
    pending_certs = 0
    pending_leaves = 0
    pending_fees = 0

    if roll:
        c.execute("SELECT id, name FROM students WHERE roll_number = ?", (roll,))
        st = c.fetchone()
        if st:
            sid, student_name = st
            c.execute("SELECT COUNT(DISTINCT date) FROM attendance")
            total_days = c.fetchone()[0] or 1
            c.execute("SELECT COUNT(*) FROM attendance WHERE student_id = ?", (sid,))
            present_days = c.fetchone()[0]
            attendance_pct = round((present_days / total_days) * 100, 1)

        c.execute("SELECT grade, credits FROM academic_marks WHERE roll_number = ?", (roll,))
        marks = c.fetchall()
        tp = sum(GRADE_POINTS.get(m[0], 0) * float(m[1] or 0) for m in marks)
        tc = sum(float(m[1] or 0) for m in marks)
        cgpa = round(tp / tc, 2) if tc > 0 else 0.0

        c.execute("SELECT COUNT(*) FROM certificates WHERE roll_number = ? AND status = 'Pending'", (roll,))
        pending_certs = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM leave_requests WHERE roll_number = ? AND status = 'Pending'", (roll,))
        pending_leaves = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM fee_records WHERE roll_number = ? AND status = 'Pending'", (roll,))
        pending_fees = c.fetchone()[0]

    conn.close()

    now_hm = datetime.now().strftime("%H:%M")
    active_class = "No active class right now"
    for subj, win in TIMETABLE.items():
        if win["start"] <= now_hm <= win["end"]:
            active_class = f"{subj} ({win['start']} - {win['end']})"
            break

    return jsonify({
        "roll": roll,
        "student_name": student_name,
        "attendance_pct": attendance_pct,
        "cgpa": cgpa,
        "total_tasks": total_tasks,
        "pending_requests": pending_certs + pending_leaves,
        "pending_fees": pending_fees,
        "active_class": active_class,
        "notices": notices,
    })


# ================== VELAI COURSES & DIGITAL ID ==================
AVAILABLE_COURSES = [
    {"code": "CS3501", "name": "Compiler Design", "type": "Core", "credits": 3},
    {"code": "CS3591", "name": "Computer Networks", "type": "Core", "credits": 4},
    {"code": "AD3501", "name": "Deep Learning & Generative AI", "type": "Professional Elective", "credits": 3},
    {"code": "CCS336", "name": "Cloud Services Management", "type": "Professional Elective", "credits": 3},
    {"code": "OIT351", "name": "Full Stack Web Development", "type": "Open Elective", "credits": 3},
    {"code": "OAI352", "name": "Prompt Engineering & LLM Ops", "type": "Open Elective", "credits": 3},
]


@app.route("/api/courses")
def get_courses():
    return jsonify(AVAILABLE_COURSES)


@app.route("/api/enrollments", methods=["GET", "POST", "DELETE"])
def handle_enrollments():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        code = (data.get("course_code") or "").strip()
        course = next((x for x in AVAILABLE_COURSES if x["code"] == code), None)
        if not roll or not course:
            conn.close()
            return jsonify({"success": False, "message": "Valid roll number and course code required."})
        try:
            c.execute(
                "INSERT INTO course_enrollments (roll_number, course_code, course_name, course_type, credits, enrolled_at) VALUES (?, ?, ?, ?, ?, ?)",
                (roll, course["code"], course["name"], course["type"], course["credits"], datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()
            return jsonify({"success": True, "message": f"Enrolled in {course['code']} - {course['name']}."})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"success": False, "message": "Already enrolled in this course."})

    if request.method == "DELETE":
        enroll_id = request.args.get("id")
        c.execute("DELETE FROM course_enrollments WHERE id = ?", (enroll_id,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})

    roll = (request.args.get("roll") or "").strip()
    c.execute(
        "SELECT id, course_code, course_name, course_type, credits, enrolled_at FROM course_enrollments WHERE roll_number = ? ORDER BY id DESC",
        (roll,),
    )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "course_code": r[1], "course_name": r[2], "course_type": r[3], "credits": r[4], "enrolled_at": r[5]}
        for r in rows
    ])


@app.route("/api/digital_id/<roll>")
def get_digital_id(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, name, roll_number, registered_at FROM students WHERE roll_number = ?", (roll,))
    st = c.fetchone()
    if not st:
        conn.close()
        return jsonify({"success": False, "message": "Student not found."})
    sid, name, rno, reg_at = st
    c.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_days = c.fetchone()[0] or 1
    c.execute("SELECT COUNT(*) FROM attendance WHERE student_id = ?", (sid,))
    present_days = c.fetchone()[0]
    att_pct = round((present_days / total_days) * 100, 1)

    c.execute("SELECT grade, credits FROM academic_marks WHERE roll_number = ?", (rno,))
    marks = c.fetchall()
    tp = sum(GRADE_POINTS.get(m[0], 0) * float(m[1] or 0) for m in marks)
    tc = sum(float(m[1] or 0) for m in marks)
    cgpa = round(tp / tc, 2) if tc > 0 else 0.0
    conn.close()

    return jsonify({
        "success": True,
        "name": name,
        "roll": rno,
        "department": "B.E. Computer Science & Engineering",
        "academic_year": "2026 - 2027",
        "attendance_pct": att_pct,
        "cgpa": cgpa,
        "card_code": f"VHT-ID-{rno}",
        "registered_at": reg_at or "2026",
    })


@app.route("/curriculum")
def curriculum_page():
    return render_template("curriculum.html")


@app.route("/api/curriculum")
def get_curriculum():
    sem = request.args.get("semester", "").strip()
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if sem and sem.isdigit():
        c.execute(
            "SELECT id, semester, course_code, course_title, category, ltp, credits, syllabus_summary FROM curriculum_courses WHERE semester = ? ORDER BY id ASC",
            (int(sem),),
        )
    else:
        c.execute(
            "SELECT id, semester, course_code, course_title, category, ltp, credits, syllabus_summary FROM curriculum_courses ORDER BY semester ASC, id ASC"
        )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {
            "id": r[0], "semester": r[1], "course_code": r[2], "course_title": r[3],
            "category": r[4], "ltp": r[5], "credits": r[6], "syllabus_summary": r[7],
        }
        for r in rows
    ])


@app.route("/api/student_details/<roll>", methods=["GET", "POST"])
def handle_student_details(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        c.execute(
            """
            INSERT INTO student_profiles (roll_number, email, phone, department, batch, semester, section, mentor_name, dob, address, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(roll_number) DO UPDATE SET
                email=excluded.email,
                phone=excluded.phone,
                department=excluded.department,
                batch=excluded.batch,
                semester=excluded.semester,
                section=excluded.section,
                mentor_name=excluded.mentor_name,
                dob=excluded.dob,
                address=excluded.address,
                updated_at=excluded.updated_at
            """,
            (
                roll,
                (data.get("email") or "").strip(),
                (data.get("phone") or "").strip(),
                (data.get("department") or "B.E. Computer Science & Engineering").strip(),
                (data.get("batch") or "2023 - 2027").strip(),
                (data.get("semester") or "Sem 5").strip(),
                (data.get("section") or "A").strip(),
                (data.get("mentor_name") or "Dr. K. Priya").strip(),
                (data.get("dob") or "").strip(),
                (data.get("address") or "").strip(),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Student details saved successfully!"})

    c.execute(
        "SELECT email, phone, department, batch, semester, section, mentor_name, dob, address, updated_at FROM student_profiles WHERE roll_number = ?",
        (roll,),
    )
    row = c.fetchone()
    conn.close()
    if not row:
        return jsonify({
            "roll_number": roll, "email": "", "phone": "",
            "department": "B.E. Computer Science & Engineering",
            "batch": "2023 - 2027", "semester": "Sem 5", "section": "A",
            "mentor_name": "Dr. K. Priya", "dob": "", "address": "", "updated_at": ""
        })
    return jsonify({
        "roll_number": roll, "email": row[0], "phone": row[1], "department": row[2],
        "batch": row[3], "semester": row[4], "section": row[5], "mentor_name": row[6],
        "dob": row[7], "address": row[8], "updated_at": row[9]
    })


QUIZ_BANK = {
    "Python Programming": [
        {"q": "Which keyword defines a function in Python?", "opts": ["func", "def", "function", "lambda"], "ans": 1},
        {"q": "What is the time complexity of dictionary key lookup on average?", "opts": ["O(n)", "O(log n)", "O(1)", "O(n^2)"], "ans": 2},
        {"q": "Which data type is immutable in Python?", "opts": ["list", "dict", "set", "tuple"], "ans": 3},
    ],
    "Data Structures": [
        {"q": "Which data structure follows LIFO order?", "opts": ["Queue", "Stack", "Linked List", "Heap"], "ans": 1},
        {"q": "In-order traversal of a BST produces elements in:", "opts": ["Reverse order", "Random order", "Sorted order", "Level order"], "ans": 2},
        {"q": "Which algorithm finds shortest paths from a single source with non-negative weights?", "opts": ["Dijkstra", "Kruskal", "Prim", "DFS"], "ans": 0},
    ],
    "Machine Learning": [
        {"q": "Which metric is best for imbalanced binary classification?", "opts": ["Accuracy", "F1-Score", "MSE", "R-squared"], "ans": 1},
        {"q": "Which technique reduces overfitting by randomly dropping neurons?", "opts": ["BatchNorm", "Dropout", "Pooling", "PCA"], "ans": 1},
        {"q": "K-Means is an example of:", "opts": ["Supervised learning", "Unsupervised learning", "Reinforcement learning", "Transfer learning"], "ans": 1},
    ],
}


@app.route("/api/attendance_predictor/<roll>")
def attendance_predictor(roll):
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, name FROM students WHERE roll_number = ?", (roll,))
    st = c.fetchone()
    if not st:
        conn.close()
        return jsonify({"success": False, "message": "Student not found."})
    sid, name = st
    c.execute("SELECT COUNT(DISTINCT date) FROM attendance")
    total_days = c.fetchone()[0] or 0
    c.execute("SELECT COUNT(*) FROM attendance WHERE student_id = ?", (sid,))
    present_days = c.fetchone()[0] or 0
    conn.close()

    pct = round((present_days / total_days) * 100, 1) if total_days > 0 else 0.0
    if total_days == 0:
        needed = 0
        bunkable = 0
        status = "No class days recorded yet"
    elif pct >= 75.0:
        needed = 0
        bunkable = max(0, int((present_days / 0.75) - total_days))
        status = "Eligible (>= 75%)"
    else:
        bunkable = 0
        # (present + x) / (total + x) >= 0.75 => x >= 3*total - 4*present
        needed = max(1, 3 * total_days - 4 * present_days)
        status = "Shortage (< 75%)"

    return jsonify({
        "success": True,
        "name": name,
        "roll": roll,
        "present_days": present_days,
        "total_days": total_days,
        "percentage": pct,
        "status": status,
        "classes_needed_for_75": needed,
        "safe_absences": bunkable,
    })


@app.route("/api/quiz", methods=["GET", "POST"])
def handle_quiz():
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        subject = (data.get("subject") or "").strip()
        answers = data.get("answers") or []
        questions = QUIZ_BANK.get(subject, [])
        if not roll or not questions:
            return jsonify({"success": False, "message": "Roll number and valid subject are required."})
        score = sum(1 for i, q in enumerate(questions) if i < len(answers) and answers[i] == q["ans"])
        total = len(questions)
        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute(
            "INSERT INTO quiz_attempts (roll_number, subject, score, total, attempted_at) VALUES (?, ?, ?, ?, ?)",
            (roll, subject, score, total, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "score": score, "total": total})

    subject = (request.args.get("subject") or "Python Programming").strip()
    roll = (request.args.get("roll") or "").strip()
    questions = [{"q": q["q"], "opts": q["opts"]} for q in QUIZ_BANK.get(subject, [])]
    history = []
    if roll:
        conn = sqlite3.connect("database.db")
        c = conn.cursor()
        c.execute(
            "SELECT subject, score, total, attempted_at FROM quiz_attempts WHERE roll_number = ? ORDER BY id DESC LIMIT 10",
            (roll,),
        )
        history = [{"subject": r[0], "score": r[1], "total": r[2], "attempted_at": r[3]} for r in c.fetchall()]
        conn.close()
    return jsonify({"subjects": list(QUIZ_BANK.keys()), "subject": subject, "questions": questions, "history": history})


@app.route("/api/academic_calendar")
def get_academic_calendar():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, event_date, title, category, description FROM academic_calendar ORDER BY event_date ASC")
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "event_date": r[1], "title": r[2], "category": r[3], "description": r[4]}
        for r in rows
    ])


@app.route("/api/library", methods=["GET", "POST"])
def handle_library():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        action = (data.get("action") or "issue").strip()
        roll = (data.get("roll_number") or "").strip()
        if action == "return":
            issue_id = data.get("issue_id")
            c.execute("SELECT book_id, status FROM book_issues WHERE id = ?", (issue_id,))
            row = c.fetchone()
            if row and row[1] == "Issued":
                c.execute("UPDATE book_issues SET status = 'Returned' WHERE id = ?", (issue_id,))
                c.execute("UPDATE library_books SET available_copies = available_copies + 1 WHERE id = ?", (row[0],))
                conn.commit()
            conn.close()
            return jsonify({"success": True, "message": "Book returned."})

        book_id = data.get("book_id")
        if not roll or not book_id:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and book ID required."})
        c.execute("SELECT title, available_copies FROM library_books WHERE id = ?", (book_id,))
        bk = c.fetchone()
        if not bk or bk[1] <= 0:
            conn.close()
            return jsonify({"success": False, "message": "Book not available."})
        from datetime import timedelta
        today = datetime.now()
        due = (today + timedelta(days=14)).strftime("%Y-%m-%d")
        c.execute(
            "INSERT INTO book_issues (book_id, roll_number, book_title, issue_date, due_date, status) VALUES (?, ?, ?, ?, ?, 'Issued')",
            (book_id, roll, bk[0], today.strftime("%Y-%m-%d"), due),
        )
        c.execute("UPDATE library_books SET available_copies = available_copies - 1 WHERE id = ?", (book_id,))
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"Issued '{bk[0]}' (Due: {due})."})

    roll = (request.args.get("roll") or "").strip()
    c.execute("SELECT id, isbn, title, author, category, available_copies FROM library_books ORDER BY id ASC")
    books = [
        {"id": r[0], "isbn": r[1], "title": r[2], "author": r[3], "category": r[4], "available_copies": r[5]}
        for r in c.fetchall()
    ]
    issued = []
    if roll:
        c.execute(
            "SELECT id, book_title, issue_date, due_date, status FROM book_issues WHERE roll_number = ? ORDER BY id DESC",
            (roll,),
        )
        issued = [
            {"id": r[0], "book_title": r[1], "issue_date": r[2], "due_date": r[3], "status": r[4]}
            for r in c.fetchall()
        ]
    conn.close()
    return jsonify({"books": books, "issued": issued})


@app.route("/api/projects", methods=["GET", "POST", "DELETE"])
def handle_projects():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        ptype = (data.get("project_type") or "Capstone Project").strip()
        title = (data.get("title") or "").strip()
        guide = (data.get("guide_name") or "").strip()
        milestone = (data.get("milestone") or "").strip()
        status = (data.get("status") or "In Progress").strip()
        if not roll or not title or not guide or not milestone:
            conn.close()
            return jsonify({"success": False, "message": "All project fields are required."})
        c.execute(
            "INSERT INTO student_projects (roll_number, project_type, title, guide_name, milestone, status, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (roll, ptype, title, guide, milestone, status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Project milestone logged."})

    if request.method == "DELETE":
        pid = request.args.get("id")
        c.execute("DELETE FROM student_projects WHERE id = ?", (pid,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})

    roll = (request.args.get("roll") or "").strip()
    c.execute(
        "SELECT id, project_type, title, guide_name, milestone, status, updated_at FROM student_projects WHERE roll_number = ? ORDER BY id DESC",
        (roll,),
    )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "project_type": r[1], "title": r[2], "guide_name": r[3], "milestone": r[4], "status": r[5], "updated_at": r[6]}
        for r in rows
    ])


@app.route("/api/campus_passes", methods=["GET", "POST"])
def handle_campus_passes():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        pass_type = (data.get("pass_type") or "Bus Pass").strip()
        details = (data.get("details") or "").strip()
        if not roll or not details:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and details are required."})
        pass_code = f"VHT-PASS-{str(_uuid.uuid4())[:6].upper()}"
        c.execute(
            "INSERT INTO campus_passes (roll_number, pass_type, details, status, pass_code, created_at) VALUES (?, ?, ?, 'Approved', ?, ?)",
            (roll, pass_type, details, pass_code, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{pass_type} issued ({pass_code})."})

    roll = (request.args.get("roll") or "").strip()
    c.execute(
        "SELECT id, pass_type, details, status, pass_code, created_at FROM campus_passes WHERE roll_number = ? ORDER BY id DESC",
        (roll,),
    )
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "pass_type": r[1], "details": r[2], "status": r[3], "pass_code": r[4], "created_at": r[5]}
        for r in rows
    ])


ALUMNI_DIRECTORY = [
    {"name": "Arun Prasad", "batch": "2021", "company": "Zoho Corp", "role": "Member Technical Staff", "domain": "Backend & Cloud"},
    {"name": "Divya Lakshmi", "batch": "2022", "company": "TCS Digital", "role": "Systems Engineer", "domain": "AI & Data Science"},
    {"name": "Karthik Raja", "batch": "2020", "company": "Amazon", "role": "SDE-II", "domain": "Distributed Systems"},
    {"name": "Sneha Ramesh", "batch": "2023", "company": "Infosys Finacle", "role": "Full Stack Developer", "domain": "React & Python"},
]

MESS_MENU = [
    {"day": "Monday", "breakfast": "Idli, Sambar, Chutney", "lunch": "Rice, Sambar, Poriyal, Curd", "dinner": "Chapati, Dal Fry, Veg Kurma"},
    {"day": "Tuesday", "breakfast": "Pongal, Vada, Chutney", "lunch": "Variety Rice, Potato Fry, Appalam", "dinner": "Dosa, Tomato Chutney"},
    {"day": "Wednesday", "breakfast": "Poori, Masala", "lunch": "Rice, Karakozhambu, Egg/Paneer", "dinner": "Veg Pulao, Raita"},
    {"day": "Thursday", "breakfast": "Dosa, Sambar", "lunch": "Rice, Rasam, Kootu, Curd", "dinner": "Idiyappam, Coconut Milk / Kurma"},
    {"day": "Friday", "breakfast": "Uthappam, Chutney", "lunch": "Veg Biryani, Raita, Sweet", "dinner": "Chapati, Channa Masala"},
    {"day": "Saturday", "breakfast": "Rava Khichdi, Chutney", "lunch": "Rice, Mor Kozhambu, Poriyal", "dinner": "Parotta, Salna"},
    {"day": "Sunday", "breakfast": "Masala Dosa, Coffee", "lunch": "Special Biryani / Chicken & Paneer", "dinner": "Light Tiffin & Milk"},
]

STUDENT_CLUBS = [
    {"name": "AI & Robotics Club", "coordinator": "Dr. S. Anitha", "schedule": "Wednesdays 03:30 PM"},
    {"name": "Coding & CP Club", "coordinator": "Prof. R. Karthik", "schedule": "Fridays 03:30 PM"},
    {"name": "NSS (National Service Scheme)", "coordinator": "Dr. L. Meenakshi", "schedule": "Saturdays 09:30 AM"},
    {"name": "IEEE Student Branch", "coordinator": "Dr. K. Priya", "schedule": "Thursdays 04:00 PM"},
]


@app.route("/api/alumni", methods=["GET", "POST"])
def handle_alumni():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        alumni_name = (data.get("alumni_name") or "").strip()
        company = (data.get("company") or "").strip()
        topic = (data.get("topic") or "").strip()
        if not roll or not alumni_name or not topic:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, alumni, and topic are required."})
        c.execute(
            "INSERT INTO alumni_requests (roll_number, alumni_name, company, topic, status, created_at) VALUES (?, ?, ?, ?, 'Requested', ?)",
            (roll, alumni_name, company, topic, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"Mentorship request sent to {alumni_name}."})

    roll = (request.args.get("roll") or "").strip()
    reqs = []
    if roll:
        c.execute(
            "SELECT id, alumni_name, company, topic, status, created_at FROM alumni_requests WHERE roll_number = ? ORDER BY id DESC",
            (roll,),
        )
        reqs = [{"id": r[0], "alumni_name": r[1], "company": r[2], "topic": r[3], "status": r[4], "created_at": r[5]} for r in c.fetchall()]
    conn.close()
    return jsonify({"directory": ALUMNI_DIRECTORY, "requests": reqs})


@app.route("/api/hostel", methods=["GET", "POST"])
def handle_hostel():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        block_room = (data.get("block_room") or "").strip()
        issue_type = (data.get("issue_type") or "Mess Feedback").strip()
        details = (data.get("details") or "").strip()
        if not roll or not block_room or not details:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, block/room, and details are required."})
        c.execute(
            "INSERT INTO hostel_requests (roll_number, block_room, issue_type, details, status, created_at) VALUES (?, ?, ?, ?, 'Submitted', ?)",
            (roll, block_room, issue_type, details, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Hostel / Mess request submitted."})

    roll = (request.args.get("roll") or "").strip()
    reqs = []
    if roll:
        c.execute(
            "SELECT id, block_room, issue_type, details, status, created_at FROM hostel_requests WHERE roll_number = ? ORDER BY id DESC",
            (roll,),
        )
        reqs = [{"id": r[0], "block_room": r[1], "issue_type": r[2], "details": r[3], "status": r[4], "created_at": r[5]} for r in c.fetchall()]
    conn.close()
    return jsonify({"menu": MESS_MENU, "requests": reqs})


@app.route("/api/clubs", methods=["GET", "POST", "DELETE"])
def handle_clubs():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        club_name = (data.get("club_name") or "").strip()
        if not roll or not club_name:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and club name required."})
        try:
            c.execute(
                "INSERT INTO club_memberships (roll_number, club_name, role, joined_at) VALUES (?, ?, 'Member', ?)",
                (roll, club_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()
            return jsonify({"success": True, "message": f"Joined {club_name}!"})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"success": False, "message": "Already a member of this club."})

    if request.method == "DELETE":
        cid = request.args.get("id")
        c.execute("DELETE FROM club_memberships WHERE id = ?", (cid,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})

    roll = (request.args.get("roll") or "").strip()
    joined = []
    if roll:
        c.execute("SELECT id, club_name, role, joined_at FROM club_memberships WHERE roll_number = ? ORDER BY id DESC", (roll,))
        joined = [{"id": r[0], "club_name": r[1], "role": r[2], "joined_at": r[3]} for r in c.fetchall()]
    conn.close()
    return jsonify({"clubs": STUDENT_CLUBS, "joined": joined})


FACULTY_DIRECTORY = [
    {"name": "Dr. K. Priya", "dept": "CSE", "specialization": "Python & Cloud Systems", "cabin": "CS-201", "hours": "Mon-Fri 02:00 PM - 04:00 PM"},
    {"name": "Prof. R. Karthik", "dept": "CSE", "specialization": "Algorithms & Competitive Coding", "cabin": "CS-202", "hours": "Tue-Thu 03:00 PM - 04:30 PM"},
    {"name": "Dr. S. Anitha", "dept": "AI & DS", "specialization": "Deep Learning & Computer Vision", "cabin": "AI-101", "hours": "Mon-Wed 11:00 AM - 01:00 PM"},
    {"name": "Prof. M. Vignesh", "dept": "IT", "specialization": "Cloud & DevOps", "cabin": "CS-304", "hours": "Wed-Fri 02:30 PM - 04:00 PM"},
]

CIRCULARS_DATA = [
    {"ref": "VHT/CIR/2026/104", "date": "2026-12-24", "title": "End-Semester Practical Exam Schedule", "dept": "Exam Cell", "summary": "Lab exams commence from Jan 12, 2027. Carry Hall Ticket & Record."},
    {"ref": "VHT/CIR/2026/103", "date": "2026-12-20", "title": "AICTE IDEA Lab Winter Bootcamp", "dept": "Innovation Cell", "summary": "3-day hands-on 3D printing & IoT workshop open to all departments."},
    {"ref": "VHT/CIR/2026/102", "date": "2026-12-15", "title": "Scholarship Renewal Deadline", "dept": "Admin Office", "summary": "Submit First Graduate & Merit renewal forms before Jan 10, 2027."},
]

JOB_OPENINGS = [
    {"company": "Zoho Corp", "role": "Software Developer Intern", "ctc": "₹25,000/mo", "eligibility": "CGPA >= 7.5", "deadline": "2027-01-15"},
    {"company": "TCS Digital", "role": "Systems Engineer", "ctc": "7.0 LPA", "eligibility": "CGPA >= 7.0, No Arrears", "deadline": "2027-01-20"},
    {"company": "Infosys SP", "role": "Specialist Programmer", "ctc": "9.5 LPA", "eligibility": "CGPA >= 8.0", "deadline": "2027-01-25"},
    {"company": "Freshworks", "role": "Full Stack Intern", "ctc": "₹30,000/mo", "eligibility": "All CS/IT/AI&DS", "deadline": "2027-01-30"},
]


@app.route("/api/faculty")
def get_faculty():
    return jsonify(FACULTY_DIRECTORY)


@app.route("/api/circulars")
def get_circulars():
    return jsonify(CIRCULARS_DATA)


@app.route("/api/lost_found", methods=["GET", "POST"])
def handle_lost_found():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        if data.get("action") == "claim":
            c.execute("UPDATE lost_found_items SET status = 'Claimed' WHERE id = ?", (data.get("id"),))
            conn.commit()
            conn.close()
            return jsonify({"success": True})
        roll = (data.get("roll_number") or "").strip()
        itype = (data.get("item_type") or "Lost").strip()
        iname = (data.get("item_name") or "").strip()
        loc = (data.get("location") or "").strip()
        contact = (data.get("contact") or "").strip()
        if not roll or not iname or not loc:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, item name, and location required."})
        c.execute(
            "INSERT INTO lost_found_items (roll_number, item_type, item_name, location, contact, status, created_at) VALUES (?, ?, ?, ?, ?, 'Open', ?)",
            (roll, itype, iname, loc, contact, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "Lost & Found item posted."})

    c.execute("SELECT id, roll_number, item_type, item_name, location, contact, status, created_at FROM lost_found_items ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "roll_number": r[1], "item_type": r[2], "item_name": r[3], "location": r[4], "contact": r[5], "status": r[6], "created_at": r[7]}
        for r in rows
    ])


@app.route("/api/sports", methods=["GET", "POST"])
def handle_sports():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        fac = (data.get("facility") or "Badminton Court").strip()
        bdate = (data.get("booking_date") or "").strip()
        slot = (data.get("time_slot") or "04:00 PM - 05:00 PM").strip()
        if not roll or not bdate:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and date required."})
        c.execute(
            "INSERT INTO sports_bookings (roll_number, facility, booking_date, time_slot, status, created_at) VALUES (?, ?, ?, ?, 'Confirmed', ?)",
            (roll, fac, bdate, slot, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{fac} slot confirmed!"})

    roll = (request.args.get("roll") or "").strip()
    c.execute("SELECT id, facility, booking_date, time_slot, status, created_at FROM sports_bookings WHERE roll_number = ? ORDER BY id DESC", (roll,))
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "facility": r[1], "booking_date": r[2], "time_slot": r[3], "status": r[4], "created_at": r[5]}
        for r in rows
    ])


@app.route("/api/revaluation", methods=["GET", "POST"])
def handle_revaluation():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        code = (data.get("course_code") or "").strip()
        rtype = (data.get("req_type") or "Revaluation").strip()
        sem = (data.get("semester") or "Sem 5").strip()
        if not roll or not code:
            conn.close()
            return jsonify({"success": False, "message": "Roll number and course code required."})
        c.execute(
            "INSERT INTO revaluation_requests (roll_number, course_code, req_type, semester, status, created_at) VALUES (?, ?, ?, ?, 'Submitted', ?)",
            (roll, code, rtype, sem, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"{rtype} application submitted for {code}."})

    roll = (request.args.get("roll") or "").strip()
    c.execute("SELECT id, course_code, req_type, semester, status, created_at FROM revaluation_requests WHERE roll_number = ? ORDER BY id DESC", (roll,))
    rows = c.fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "course_code": r[1], "req_type": r[2], "semester": r[3], "status": r[4], "created_at": r[5]}
        for r in rows
    ])


@app.route("/api/jobs", methods=["GET", "POST"])
def handle_jobs():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    if request.method == "POST":
        data = request.json or {}
        roll = (data.get("roll_number") or "").strip()
        comp = (data.get("company") or "").strip()
        role = (data.get("role_title") or "").strip()
        if not roll or not comp or not role:
            conn.close()
            return jsonify({"success": False, "message": "Roll number, company, and role required."})
        try:
            c.execute(
                "INSERT INTO job_applications (roll_number, company, role_title, status, applied_at) VALUES (?, ?, ?, 'Applied', ?)",
                (roll, comp, role, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
            conn.close()
            return jsonify({"success": True, "message": f"Applied to {comp} ({role})!"})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({"success": False, "message": "Already applied to this role."})

    roll = (request.args.get("roll") or "").strip()
    applied = []
    if roll:
        c.execute("SELECT id, company, role_title, status, applied_at FROM job_applications WHERE roll_number = ? ORDER BY id DESC", (roll,))
        applied = [{"id": r[0], "company": r[1], "role_title": r[2], "status": r[3], "applied_at": r[4]} for r in c.fetchall()]
    conn.close()
    return jsonify({"openings": JOB_OPENINGS, "applied": applied})


@app.route("/faculty_dashboard")
def faculty_dashboard():
    if not session.get("faculty_logged_in") and not session.get("logged_in"):
        return redirect(url_for("login_page"))
    return render_template("faculty_dashboard.html", faculty_id=session.get("faculty_id") or session.get("admin_user", "faculty"))


@app.route("/api/faculty_activity")
@faculty_or_admin_required
def faculty_activity():
    fid = (request.args.get("faculty_id") or session.get("faculty_id") or session.get("admin_user") or "faculty").strip()
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, content, category, posted_at FROM notices WHERE posted_by = ? ORDER BY id DESC", (fid,))
    notices = [{"id": r[0], "content": r[1], "category": r[2], "posted_at": r[3]} for r in c.fetchall()]
    c.execute("SELECT id, title, subject, task_type, due_date, created_at FROM academic_tasks WHERE posted_by = ? ORDER BY id DESC", (fid,))
    tasks = [{"id": r[0], "title": r[1], "subject": r[2], "task_type": r[3], "due_date": r[4], "created_at": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, meeting_date, notes, action_plan FROM mentoring_logs WHERE mentor_name = ? ORDER BY id DESC", (fid,))
    mentoring = [{"id": r[0], "roll_number": r[1], "meeting_date": r[2], "notes": r[3], "action_plan": r[4]} for r in c.fetchall()]
    conn.close()
    return jsonify({"faculty_id": fid, "notices": notices, "tasks": tasks, "mentoring": mentoring})


@app.route("/api/admin_overview")
@login_required
def admin_overview():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("SELECT id, content, category, posted_at, COALESCE(posted_by, 'admin') FROM notices ORDER BY id DESC LIMIT 20")
    notices = [{"id": r[0], "content": r[1], "category": r[2], "posted_at": r[3], "posted_by": r[4]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, course_code, req_type, semester, status FROM revaluation_requests ORDER BY id DESC LIMIT 20")
    revals = [{"id": r[0], "roll": r[1], "code": r[2], "type": r[3], "sem": r[4], "status": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, book_title, due_date, status FROM book_issues ORDER BY id DESC LIMIT 20")
    library = [{"id": r[0], "roll": r[1], "book": r[2], "due": r[3], "status": r[4]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, project_type, title, guide_name, milestone, status FROM student_projects ORDER BY id DESC LIMIT 20")
    projects = [{"id": r[0], "roll": r[1], "type": r[2], "title": r[3], "guide": r[4], "milestone": r[5], "status": r[6]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, pass_type, details, pass_code, status FROM campus_passes ORDER BY id DESC LIMIT 20")
    passes = [{"id": r[0], "roll": r[1], "type": r[2], "details": r[3], "code": r[4], "status": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, item_type, item_name, location, status FROM lost_found_items ORDER BY id DESC LIMIT 20")
    lost_found = [{"id": r[0], "roll": r[1], "type": r[2], "name": r[3], "location": r[4], "status": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, facility, booking_date, time_slot, status FROM sports_bookings ORDER BY id DESC LIMIT 20")
    sports = [{"id": r[0], "roll": r[1], "facility": r[2], "date": r[3], "slot": r[4], "status": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, company, role_title, status, applied_at FROM job_applications ORDER BY id DESC LIMIT 20")
    jobs = [{"id": r[0], "roll": r[1], "company": r[2], "role": r[3], "status": r[4], "at": r[5]} for r in c.fetchall()]
    c.execute("SELECT id, roll_number, block_room, issue_type, details, status FROM hostel_requests ORDER BY id DESC LIMIT 20")
    hostel = [{"id": r[0], "roll": r[1], "room": r[2], "type": r[3], "details": r[4], "status": r[5]} for r in c.fetchall()]
    conn.close()
    return jsonify({
        "notices": notices, "revaluations": revals, "library": library,
        "projects": projects, "passes": passes, "lost_found": lost_found,
        "sports": sports, "jobs": jobs, "hostel": hostel,
    })


# Initialize database on module load (for Gunicorn / Render)
init_db()

# ================== MAIN ==================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
