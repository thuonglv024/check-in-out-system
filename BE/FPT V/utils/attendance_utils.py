"""
Attendance logging and management utilities.
"""
import os
import pandas as pd
from datetime import datetime


def log_attendance(name, status="IN", confidence=0.0, csv_path="data/attendance.csv"):
    """
    Log attendance entry to CSV file.
    
    Args:
        name: Person's name
        status: "IN" or "OUT"
        confidence: Recognition confidence score
        csv_path: Path to attendance CSV file
    """
    # Ensure data directory exists
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    # Create CSV if it doesn't exist
    if not os.path.exists(csv_path):
        pd.DataFrame(
            columns=["Name", "Date", "Time", "Status", "Confidence"]
        ).to_csv(csv_path, index=False)
    
    # Get current timestamp
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    
    # Create new entry
    entry = pd.DataFrame(
        [[name, date, time, status, round(confidence, 3)]],
        columns=["Name", "Date", "Time", "Status", "Confidence"]
    )
    
    # Append to CSV
    entry.to_csv(csv_path, mode='a', header=False, index=False)
    
    print(f"✅ Logged: {name} - {status} at {time} (confidence: {confidence:.2f})")


def get_today_attendance(csv_path="data/attendance.csv"):
    """
    Get today's attendance records.
    
    Args:
        csv_path: Path to attendance CSV file
        
    Returns:
        DataFrame with today's attendance
    """
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=["Name", "Date", "Time", "Status", "Confidence"])
    
    df = pd.read_csv(csv_path)
    today = datetime.now().strftime("%Y-%m-%d")
    
    return df[df["Date"] == today]


def get_attendance_summary(csv_path="data/attendance.csv", date=None):
    """
    Get attendance summary for a specific date.
    
    Args:
        csv_path: Path to attendance CSV file
        date: Date string (YYYY-MM-DD), defaults to today
        
    Returns:
        DataFrame with summary statistics
    """
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    
    df = pd.read_csv(csv_path)
    
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    
    day_data = df[df["Date"] == date]
    
    # Group by name and get first IN and last OUT
    summary = day_data.groupby("Name").agg({
        "Time": ["first", "last"],
        "Status": "count"
    }).reset_index()
    
    summary.columns = ["Name", "First Entry", "Last Entry", "Total Entries"]
    
    return summary


def export_attendance(csv_path="data/attendance.csv", output_path=None, start_date=None, end_date=None):
    """
    Export attendance records to a new CSV file.
    
    Args:
        csv_path: Path to attendance CSV file
        output_path: Output file path (defaults to attendance_export_YYYYMMDD.csv)
        start_date: Start date filter (YYYY-MM-DD)
        end_date: End date filter (YYYY-MM-DD)
    """
    if not os.path.exists(csv_path):
        print("❌ No attendance data found")
        return
    
    df = pd.read_csv(csv_path)
    
    # Apply date filters
    if start_date:
        df = df[df["Date"] >= start_date]
    if end_date:
        df = df[df["Date"] <= end_date]
    
    # Generate output path if not provided
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"data/attendance_export_{timestamp}.csv"
    
    # Export
    df.to_csv(output_path, index=False)
    print(f"✅ Exported {len(df)} records to {output_path}")


if __name__ == "__main__":
    # Test attendance logging
    log_attendance("Test User", "IN", 0.95)
    print("\nToday's Attendance:")
    print(get_today_attendance())
