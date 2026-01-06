import time
import pandas as pd
from datetime import datetime

# --- MOCK OPERATIONAL DATABASE (attendance_db) ---
# Table employees: Master data
MOCK_EMPLOYEES = [
    {"employee_id": "EMP001", "name": "Nguyen Van A", "dept": "IT", "position": "Developer"},
    {"employee_id": "EMP002", "name": "Tran Thi B", "dept": "HR", "position": "Manager"},
    {"employee_id": "EMP003", "name": "Le Van C", "dept": "Sales", "position": "Intern"},
]

# Table cameras: Metadata describing entrance/exit
MOCK_CAMERAS = [
    {"camera_id": "CAM_01", "location": "Main Gate (Entrance)", "type": "Entrance"},
    {"camera_id": "CAM_02", "location": "Back Gate (Exit)", "type": "Exit"},
]

# Table attendance_logs: Storing check-in/out events
# Note: Stores both successful and failed recognitions
MOCK_LOGS = [
    {"log_id": 1, "employee_id": "EMP001", "timestamp": "2023-10-27 07:55:00", "camera_id": "CAM_01", "status": "Success"},
    {"log_id": 2, "employee_id": "EMP002", "timestamp": "2023-10-27 08:05:00", "camera_id": "CAM_01", "status": "Success"},
    {"log_id": 3, "employee_id": None,     "timestamp": "2023-10-27 08:10:00", "camera_id": "CAM_01", "status": "Failed"}, # Unknown person
]

# --- MOCK API FUNCTIONS ---

def get_employees():
    return pd.DataFrame(MOCK_EMPLOYEES)

def get_cameras():
    # Return list of cameras for Frontend Selectbox
    return [cam["location"] for cam in MOCK_CAMERAS]

def get_logs():
    # Join data to show names instead of IDs (Backend Logic Simulation)
    logs_view = []
    for log in MOCK_LOGS:
        emp_name = "Unknown"
        if log["employee_id"]:
            # Find employee name by ID
            emp = next((e for e in MOCK_EMPLOYEES if e["employee_id"] == log["employee_id"]), None)
            if emp: emp_name = emp["name"]
        
        # Ensure the order matches what app.py expects for renaming
        logs_view.append({
            "timestamp": log["timestamp"],
            "camera_id": log["camera_id"],
            "employee_name": emp_name,
            "status": log["status"]
        })
    return pd.DataFrame(logs_view)

def process_attendance(image, selected_camera_location):
    """
    Simulates the process:
    1. BE receives image -> Sends to attendance_ml_db to match Vector
    2. Returns result -> Writes to attendance_logs
    """
    time.sleep(1.5) # Simulate AI processing delay
    
    # Mock Logic: 
    # If "Main Gate" is selected -> Return Success (Simulate matching a known user)
    # If any other camera -> Return Fail (Simulate unknown person)
    if "Main Gate" in selected_camera_location:
        return {
            "success": True,
            "employee_id": "EMP001",
            "name": "Nguyen Van A",
            "message": "Check-in successful!"
        }
    else:
        # Case: Unknown person or mismatched vector
        return {
            "success": False,
            "employee_id": None,
            "name": "Unknown",
            "message": "Identification failed! Please try again."
        }