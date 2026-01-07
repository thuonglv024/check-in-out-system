import sys
import os
import time
from datetime import datetime

import streamlit as st
import cv2
import numpy as np
import faiss
import pandas as pd
import torch
from PIL import Image

# =========================
# 1. SETUP & CONFIGURATION
# =========================

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from models.face_models import load_mtcnn, load_facenet
except ImportError:
    st.error("⚠️ Module 'models' not found. Please check your directory structure.")
    st.stop()

st.set_page_config(
    page_title="Face ID Pro",
    page_icon="🧿",
    layout="wide"
)

# =========================
# 2. UI THEME – CLEAN DARK HIGH CONTRAST
# =========================
st.markdown("""
<style>
/* APP BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e5e7eb;
}

/* TYPOGRAPHY */
h1, h2, h3, h4, h5 { color: #ffffff; }
p, span, label { color: #d1d5db; }

/* GLASS CARD */
.glass-card {
    background: rgba(0, 0, 0, 0.65);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.15);
    padding: 24px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.6);
    margin-bottom: 20px;
}
.glass-card * { color: #f9fafb; }

/* INPUTS */
.stTextInput input, .stNumberInput input, div[data-baseweb="select"] > div {
    background-color: rgba(0,0,0,0.55) !important;
    color: #ffffff !important;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.2) !important;
}
::placeholder { color: #9ca3af !important; }

/* BUTTONS */
.stButton > button {
    background: linear-gradient(90deg, #00a8ff, #2d5bff);
    color: #ffffff;
    border-radius: 12px;
    border: none;
    height: 48px;
    font-weight: 600;
    transition: all 0.25s ease;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 14px rgba(0,210,255,0.6);
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: rgba(0,0,0,0.65);
    border-right: 1px solid rgba(255,255,255,0.1);
}
section[data-testid="stSidebar"] * { color: #e5e7eb; }

/* HIDE STREAMLIT BRAND */
header { visibility: hidden; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# =========================
# 3. GLOBAL VARIABLES
# =========================
ATT_FILE = "data/attendance.csv"
FAISS_INDEX_PATH = "faiss_index/face.index"
FAISS_NAMES_PATH = "faiss_index/names.npy"

os.makedirs("data", exist_ok=True)
os.makedirs("faiss_index", exist_ok=True)

if not os.path.exists(ATT_FILE):
    pd.DataFrame(
        columns=["Name", "Date", "Time", "Status", "Gate"]
    ).to_csv(ATT_FILE, index=False)

# =========================
# 4. SIDEBAR CONFIG
# =========================
with st.sidebar:
    st.header("⚙️ App Config")
    device_options = ["cpu"]
    if torch.cuda.is_available():
        device_options.append("cuda")
    device = st.selectbox("Compute Device", device_options)

    threshold = st.slider("Recognition Threshold", 0.3, 0.9, 0.6, 0.01)
    frames_between_inference = st.slider("Frames between recognition", 1, 30, 5)

    if st.button("Reload DB"):
        st.cache_resource.clear()
        st.rerun()

# =========================
# 5. LOAD MODELS
# =========================
@st.cache_resource
def load_models(device_name):
    with st.spinner("🔮 Starting AI Engine..."):
        mtcnn = load_mtcnn(device=device_name)
        facenet = load_facenet(device=device_name)
    return mtcnn, facenet

mtcnn, facenet = load_models(device)

# =========================
# 6. FAISS DATABASE
# =========================
@st.cache_resource
def load_faiss_db():
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_NAMES_PATH):
        index = faiss.read_index(FAISS_INDEX_PATH)
        names = np.load(FAISS_NAMES_PATH, allow_pickle=True).tolist()
    else:
        index = faiss.IndexFlatL2(512)
        names = []
    return index, names

index, names = load_faiss_db()

# --- CẬP NHẬT HÀM NHẬN DIỆN ĐỂ TRẢ VỀ TỌA ĐỘ BOX ---
def recognize_face(frame, threshold_val):
    small = cv2.resize(frame, (320, 240))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    
    # Sử dụng mtcnn.detect để lấy tọa độ khuôn mặt
    boxes, probs = mtcnn.detect(rgb)
    
    if boxes is None:
        return "Unknown", 0.0, None

    # Lấy khuôn mặt có xác suất cao nhất (đầu tiên)
    box = boxes[0] 
    
    # Lấy tensor khuôn mặt để đưa vào FaceNet
    # (Gọi mtcnn(rgb) để lấy tensor chuẩn hóa như code cũ)
    face_tensor = mtcnn(rgb)
    
    if face_tensor is None:
         return "Unknown", 0.0, None

    with torch.no_grad():
        emb = facenet(face_tensor.unsqueeze(0)).cpu().numpy()

    faiss.normalize_L2(emb)
    if index.ntotal > 0:
        D, I = index.search(emb, 1)
        sim = 1 - (D[0][0] ** 2 / 4)
        if sim > threshold_val:
            return names[I[0][0]], sim, box
            
    return "Unknown", 0.0, box

def save_new_user(name, img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    face = mtcnn(rgb)
    if face is None:
        return False, "No face detected"

    with torch.no_grad():
        emb = facenet(face.unsqueeze(0)).cpu().numpy()

    faiss.normalize_L2(emb)
    index.add(emb)
    names.append(name)

    faiss.write_index(index, FAISS_INDEX_PATH)
    np.save(FAISS_NAMES_PATH, np.array(names))
    st.cache_resource.clear()
    return True, "User registered successfully"

# =========================
# 7. PAGES
# =========================

def draw_overlay(frame, text_lines, color):
    """Hàm vẽ bảng thông tin mờ ở giữa màn hình"""
    h, w, _ = frame.shape
    
    # Tạo layer overlay
    overlay = frame.copy()
    
    # Kích thước bảng thông báo
    box_w = int(w * 0.6)
    box_h = int(h * 0.3)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    
    # Vẽ hình chữ nhật nền đen mờ
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    
    # Áp dụng độ trong suốt (alpha blending)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # Vẽ viền cho bảng thông báo (cùng màu với trạng thái)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Viết chữ căn giữa
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    
    start_y = y1 + 40
    for line in text_lines:
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        text_x = x1 + (box_w - text_size[0]) // 2
        cv2.putText(frame, line, (text_x, start_y), font, font_scale, (255, 255, 255), thickness)
        start_y += 40

def page_attendance():
    # --- XÓA CỘT STATUS, CHỈ GIỮ LẠI CONFIG NHỎ TRÊN SIDEBAR ---
    with st.sidebar:
        st.subheader("📍 Station Config")
        gate_option = st.radio("Gate Mode", ["Check-IN (Entry)", "Check-OUT (Exit)"])
        cam_index = st.number_input("Camera Index", value=0, min_value=0, max_value=5)
        run = st.toggle("ACTIVATE CAMERA", value=True)

    # --- CĂN GIỮA CAMERA ---
    # Sử dụng các cột đệm (spacer) để đẩy nội dung vào giữa
    col_spacer_left, col_main, col_spacer_right = st.columns([1, 8, 1])

    with col_main:
        st.markdown('<div class="glass-card" style="text-align: center;"><h3>🎥 Face Access Control</h3>', unsafe_allow_html=True)
        frame_holder = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)

    if run:
        cap = cv2.VideoCapture(cam_index)
        cooldown = {}
        count = 0
        
        # Biến lưu trạng thái hiển thị hiện tại để giữ overlay mượt mà hơn
        current_display_name = None
        current_display_color = None
        display_timer = 0

        while cap.isOpened() and run:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera not found")
                break

            frame = cv2.flip(frame, 1)
            count += 1
            
            # Khởi tạo các biến vẽ
            draw_frame_border = False
            border_color = (0, 255, 0) # Green default
            overlay_info = []

            # Logic nhận diện
            if count % frames_between_inference == 0:
                name, sim, box = recognize_face(frame, threshold)
                
                if box is not None:
                    # Có khuôn mặt
                    draw_frame_border = True
                    
                    if name != "Unknown":
                        # Đã nhận diện
                        border_color = (0, 255, 0) # Green
                        
                        # Logic Check-in/out
                        if time.time() - cooldown.get(name, 0) > 10:
                            cooldown[name] = time.time()
                            now = datetime.now()
                            status_type = "IN" if "IN" in gate_option else "OUT"
                            
                            # Ghi Log
                            pd.DataFrame([{
                                "Name": name,
                                "Date": now.strftime("%Y-%m-%d"),
                                "Time": now.strftime("%H:%M:%S"),
                                "Status": status_type,
                                "Gate": "Main Gate"
                            }]).to_csv(ATT_FILE, mode="a", header=False, index=False)
                            
                            # Cập nhật thông tin hiển thị
                            current_display_name = name
                            current_display_color = border_color
                            display_timer = time.time() # Reset timer hiển thị bảng
                    else:
                        # Không nhận diện được
                        border_color = (0, 0, 255) # Red
                        current_display_name = None
                else:
                    # Không có mặt
                    pass

            # --- VẼ GIAO DIỆN (DRAWING UI) ---
            h, w, _ = frame.shape
            
          
            if 'box' in locals() and box is not None:
                # Vẽ viền dày xung quanh toàn bộ khung hình camera
                cv2.rectangle(frame, (0, 0), (w, h), border_color, 20) 

            # 2. Hiển thị bảng thông tin mờ (Overlay)
            # Giữ bảng thông tin hiện trong 3 giây sau khi check-in thành công
            if current_display_name and (time.time() - display_timer < 3):
                status_str = "IN" if "IN" in gate_option else "OUT"
                time_str = datetime.now().strftime("%H:%M:%S")
                lines = [
                    f"WELCOME: {current_display_name}",
                    f"STATUS: CHECK-{status_str}",
                    f"TIME: {time_str}"
                ]
                draw_overlay(frame, lines, current_display_color)

            frame_holder.image(frame, channels="BGR", use_container_width=True)
            time.sleep(0.01)

        cap.release()

def page_registration():
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 👤 New User")
        name = st.text_input("Full Name")
        save = st.button("Save")

    with c2:
        st.markdown("### 📸 Capture Face")
        img = st.camera_input("Camera", label_visibility="collapsed")

    st.markdown("</div>", unsafe_allow_html=True)

    if save:
        if not name or img is None:
            st.warning("Missing information")
        else:
            img_np = cv2.imdecode(np.frombuffer(img.getvalue(), np.uint8), 1)
            ok, msg = save_new_user(name, img_np)
            st.success(msg) if ok else st.error(msg)
            if ok:
                time.sleep(1)
                st.rerun()

def page_dashboard():
    st.markdown("### 📊 Dashboard")
    df = pd.read_csv(ATT_FILE)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Logs", len(df))
    m2.metric("Users", df["Name"].nunique())
    m3.metric("Today", datetime.now().strftime("%d/%m/%Y"))

    st.dataframe(df, use_container_width=True)
    st.download_button("Download CSV", df.to_csv(index=False), "attendance.csv")

# =========================
# 8. MAIN
# =========================
def main():
    with st.sidebar:
        st.title("Face ID Pro")
        menu = st.radio("Menu", ["Attendance", "Registration", "Dashboard"], label_visibility="collapsed")
        st.caption(f"Database: {len(names)} users")

    if menu == "Attendance":
        page_attendance()
    elif menu == "Registration":
        page_registration()
    else:
        page_dashboard()

if __name__ == "__main__":
    main()