import streamlit as st
import mock_api as api
import pandas as pd
#UI for Smart Attendance System demo

# Configure the page
st.set_page_config(page_title="Smart Attendance System", layout="wide")

# --- SIDEBAR ---
with st.sidebar:
    st.title("🔧 Control Panel")
    # Menu options in English
    menu = st.radio("Navigation", ["Monitoring Dashboard", "Check-in Demo", "Employee Records"])
    
    st.markdown("---")
    st.caption("System Status:")
    st.success("Attendance DB: Connected")
    st.success("ML Vector DB: Connected")

# --- PAGE 1: MONITORING DASHBOARD ---
if menu == "Monitoring Dashboard":
    st.title("📊 Attendance Logs")
    st.write("Real-time data from `attendance_logs` table")
    
    # Refresh button
    if st.button("Refresh Data"):
        st.toast("Data updated successfully")

    # Get data from mock API
    df_logs = api.get_logs()
    
    # Rename columns to English for display
    # (Mapping Vietnamese columns from mock_api to English)
    df_logs.columns = ["Timestamp", "Camera ID", "Employee Name", "Status"]
    
    # Function to highlight status
    def highlight_status(val):
        color = '#d4edda' if val == 'Success' else '#f8d7da' if val == 'Failed' else ''
        return f'background-color: {color}'

    # Display styled dataframe
    st.dataframe(df_logs.style.applymap(highlight_status, subset=['Status']), use_container_width=True)

# --- PAGE 2: CHECK-IN DEMO (Client Simulation) ---
elif menu == "Check-in Demo":
    st.header("📷 AI Camera Simulation")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Select camera location
        camera_list = api.get_cameras()
        selected_cam = st.selectbox("Select Camera Device:", camera_list)
        
        # Camera input
        img_file = st.camera_input(f"Livestreaming from: {selected_cam}")
        
        if img_file is not None:
            with st.spinner("Extracting Vector & Matching Data..."):
                # Call mock API
                result = api.process_attendance(img_file, selected_cam)
            
            # Display results
            if result["success"]:
                # Translate success message dynamically if needed, or rely on API
                st.success(f"✅ Check-in Successful!")
                st.metric("Employee Name", result['name'], result['employee_id'])
            else:
                st.error(f"❌ Check-in Failed!")
                st.write(f"Reason: {result['message']}") # Display API message
                st.warning("System logged 'Failed' status to database.")

    with col2:
        st.info("ℹ️ How it works:")
        st.markdown("""
        1. **Capture**: Camera captures the image.
        2. **Vectorization**: System converts face to vector (BYTEA).
        3. **Matching**: Compare with `face_embeddings` in `attendance_ml_db`.
        4. **Logging**: Save result to `attendance_logs` in `attendance_db`.
        """)

# --- PAGE 3: EMPLOYEE RECORDS ---
elif menu == "Employee Records":
    st.title("📂 Employee Master Data")
    st.write("Data from `employees` table")
    
    df_emp = api.get_employees()
    # Rename columns for better presentation
    df_emp.columns = ["Emp ID", "Full Name", "Department", "Position"]
    
    st.dataframe(df_emp, use_container_width=True)