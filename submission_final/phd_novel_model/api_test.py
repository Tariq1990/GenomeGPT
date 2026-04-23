import requests
import json
import time

URL = "http://localhost:8000"

def test_api():
    print("Testing API Endpoints...")
    
    # Wait for server to start
    time.sleep(5)
    
    # 1. Health Check
    try:
        r = requests.get(f"{URL}/")
        print(f"Health Check: {r.status_code} {r.json()}")
    except Exception as e:
        print(f"Server not reachable: {e}")
        return

    # 2. Predict
    payload = {
        "dna": "ATCGATCGTCF7L2ATCG",
        "bmi": 32.4,
        "age": 54,
        "hba1c": 6.8,
        "family_history": 1,
        "sedentary_hours": 6.0
    }
    print(f"\nSending Payload: {payload}")
    
    r = requests.post(f"{URL}/predict", json=payload)
    if r.status_code == 200:
        print("Prediction Success:")
        print(json.dumps(r.json(), indent=2))
    else:
        print(f"Prediction Failed: {r.status_code} {r.text}")

    # 3. Feedback
    feedback_payload = {
        "patient_id": "PT-TEST-001",
        "insight": "Test insight text",
        "rating": 5,
        "remarks": "Great API",
        "comments": "Great API"
    }
    r = requests.post(f"{URL}/feedback", json=feedback_payload)
    if r.status_code == 200:
        print(f"\nFeedback Logged: {r.json()}")
    else:
        print(f"Feedback Failed: {r.status_code}")

if __name__ == "__main__":
    test_api()
