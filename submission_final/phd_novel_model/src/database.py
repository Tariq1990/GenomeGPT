import sqlite3
import datetime
import os

DB_PATH = "data/patients.db"

def init_db():
    """Initialize the database and create tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create Patients Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            name TEXT,
            age REAL,
            bmi REAL,
            hba1c REAL,
            dna_sequence TEXT,
            risk_score REAL,
            clinical_insight TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create Feedback Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            insight TEXT,
            rating INTEGER,
            comments TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Backwards compatibility: ensure patient_id column exists on older DBs
    cursor.execute("PRAGMA table_info(patients)")
    cols = [row[1] for row in cursor.fetchall()]
    if "patient_id" not in cols:
        cursor.execute("ALTER TABLE patients ADD COLUMN patient_id TEXT")
    
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")

def save_patient_record(data):
    """
    Saves a patient's input data and the model's prediction result.
    Args:
        data (dict): Dictionary containing patient info and results.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO patients (patient_id, name, age, bmi, hba1c, dna_sequence, risk_score, clinical_insight)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data.get('patient_id'),
        data.get('name', 'Anonymous'),
        data.get('age'),
        data.get('bmi'),
        data.get('hba1c'),
        data.get('dna'),
        data.get('risk_score'),
        data.get('insight')
    ))
    
    conn.commit()
    conn.close()
    print(f"Saved patient record for {data.get('name')}")


def list_patient_records(limit=50):
    """
    Return the most recent patient records for history view.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        '''
        SELECT id, patient_id, name, age, bmi, hba1c, risk_score, timestamp
        FROM patients
        ORDER BY timestamp DESC
        LIMIT ?
        ''',
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    keys = ["id", "patient_id", "name", "age", "bmi", "hba1c", "risk_score", "timestamp"]
    return [dict(zip(keys, row)) for row in rows]

def save_feedback(data):
    """
    Saves clinician feedback to the database.
    Args:
        data (dict): Dictionary containing feedback info (patient_id, insight, rating, comments).
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO feedback (patient_id, insight, rating, comments)
        VALUES (?, ?, ?, ?)
    ''', (
        data.get('patient_id'),
        data.get('insight'),
        data.get('rating'),
        data.get('comments')
    ))
    
    conn.commit()
    conn.close()
    print(f"Saved feedback for Patient {data.get('patient_id')}")
