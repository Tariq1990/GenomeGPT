import sqlite3
import pandas as pd
import os

DB_PATH = "data/patients.db"

def view_data():
    if not os.path.exists(DB_PATH):
        print(f"Database not found at {DB_PATH}")
        return

    conn = sqlite3.connect(DB_PATH)
    
    print("=== PATIENTS TABLE ===")
    try:
        df_patients = pd.read_sql_query("SELECT * FROM patients", conn)
        if df_patients.empty:
            print("No patient records found.")
        else:
            print(df_patients.to_string(index=False))
    except Exception as e:
        print(f"Error reading patients table: {e}")

    print("\n" + "="*30 + "\n")

    print("=== FEEDBACK TABLE ===")
    try:
        df_feedback = pd.read_sql_query("SELECT * FROM feedback", conn)
        if df_feedback.empty:
            print("No feedback records found.")
        else:
            print(df_feedback.to_string(index=False))
    except Exception as e:
        print(f"Error reading feedback table: {e}")
        
    conn.close()

if __name__ == "__main__":
    view_data()
