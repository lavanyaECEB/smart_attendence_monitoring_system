from flask import Flask, render_template, request, jsonify
from deepface import DeepFace
import numpy as np
import cv2, os, base64, json, time
import pandas as pd
from datetime import datetime
import threading
import logging
import traceback
import time as pytime

app = Flask(__name__)

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.xlsx")
REGISTERED_FACE_DIR = os.path.join(BASE_DIR, "registered_faces")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "embeddings.json")
FALLBACK_CSV = os.path.join(BASE_DIR, "attendance_fallback.csv")

FACE_MODEL = "Facenet"
DETECTOR = "opencv"
THRESHOLD = 0.40

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

# ---------- Ensure directories ----------
os.makedirs(REGISTERED_FACE_DIR, exist_ok=True)

# ---------- Initialize Attendance File ----------
def init_attendance():
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["User ID", "Name", "Timestamp", "Source"])
        try:
            df.to_excel(ATTENDANCE_FILE, index=False, engine="openpyxl")
            logging.info("✅ Created new attendance.xlsx")
        except Exception as e:
            logging.warning(f"⚠ Could not pre-create attendance.xlsx: {e}")

init_attendance()

# ---------- Embeddings ----------
embeddings_lock = threading.Lock()
db = {}

def load_embeddings():
    if not os.path.exists(EMBEDDINGS_PATH):
        return {}
    with open(EMBEDDINGS_PATH, "r") as f:
        data = json.load(f)
    return {k: np.array(v, dtype=np.float32) for k, v in data.items()}

def save_embeddings(db):
    serial = {k: v.tolist() for k, v in db.items()}
    with open(EMBEDDINGS_PATH, "w") as f:
        json.dump(serial, f, indent=2)

db = load_embeddings()

# ---------- Attendance ----------
attendance_lock = threading.Lock()

def save_attendance(df):
    """
    Safely save to attendance.xlsx. If file is locked, write to fallback CSV.
    """
    try:
        df.to_excel(ATTENDANCE_FILE, index=False, engine="openpyxl")
        logging.info("✅ Attendance updated successfully in attendance.xlsx")
    except PermissionError:
        # Excel file open → save fallback
        try:
            header = not os.path.exists(FALLBACK_CSV)
            df.to_csv(FALLBACK_CSV, mode="a", header=header, index=False)
            logging.warning("⚠ attendance.xlsx locked. Saved to attendance_fallback.csv instead.")
        except Exception as e:
            logging.error(f"❌ Failed writing fallback CSV: {e}")
    except Exception as e:
        logging.error(f"❌ Error saving attendance: {e}")
        logging.error(traceback.format_exc())

def mark_attendance(user_id, name=None, source="Face Login"):
    """
    Marks attendance for a recognized user and saves to Excel.
    """
    with attendance_lock:
        try:
            if os.path.exists(ATTENDANCE_FILE):
                df = pd.read_excel(ATTENDANCE_FILE, engine="openpyxl")
            else:
                df = pd.DataFrame(columns=["User ID", "Name", "Timestamp", "Source"])

            for col in ["User ID", "Name", "Timestamp", "Source"]:
                if col not in df.columns:
                    df[col] = ""

            today = datetime.now().date()
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            existing = df[df["User ID"] == user_id]
            if not existing.empty:
                try:
                    last_time = pd.to_datetime(existing["Timestamp"]).max()
                    if last_time.date() == today:
                        logging.info(f"🟢 Attendance already marked for {user_id} today.")
                        return True
                except Exception:
                    pass

            new_row = {
                "User ID": user_id,
                "Name": name if name else user_id,
                "Timestamp": now,
                "Source": source,
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            save_attendance(df)
            logging.info(f"📝 Attendance marked for {user_id} ({name}) at {now}")
            return True
        except Exception as e:
            logging.error(f"❌ mark_attendance failed: {e}")
            logging.error(traceback.format_exc())
            return False

# ---------- Helper ----------
def cosine_distance(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return 1.0 - float(np.dot(a, b) / denom)

# ---------- Routes ----------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/register_face", methods=["POST"])
def register_face():
    data = request.get_json()
    user_id = data.get("user_id")
    full_name = data.get("name", user_id)
    images = data.get("images") or []
    if not user_id or not images:
        return jsonify({"ok": False, "error": "user_id and images required"}), 400

    image_b64 = images[0]
    try:
        header, b64 = image_b64.split(",", 1)
        img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (160, 160))
    except Exception as e:
        return jsonify({"ok": False, "error": f"Invalid image: {e}"}), 400

    user_dir = os.path.join(REGISTERED_FACE_DIR, user_id)
    os.makedirs(user_dir, exist_ok=True)
    path = os.path.join(user_dir, f"{int(time.time())}.jpg")
    cv2.imwrite(path, img)

    try:
        rep = DeepFace.represent(img_path=path, model_name=FACE_MODEL, detector_backend=DETECTOR)
        emb = np.array(rep[0]["embedding"], dtype=np.float32)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Failed to create embedding: {e}"}), 500

    with embeddings_lock:
        db[user_id] = emb
        save_embeddings(db)

    logging.info(f"✅ Registered {user_id} ({full_name})")
    return jsonify({"ok": True, "msg": f"Registered {full_name} successfully"})

@app.route("/face_login", methods=["POST"])
def face_login():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"ok": False, "error": "image required"}), 400

    try:
        header, b64 = data["image"].split(",", 1)
        img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (160, 160))
    except Exception as e:
        return jsonify({"ok": False, "error": f"Invalid image: {e}"}), 400

    try:
        rep = DeepFace.represent(img, model_name=FACE_MODEL, detector_backend=DETECTOR, enforce_detection=True)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Face detection failed: {e}"}), 400

    emb = np.array(rep[0]["embedding"], dtype=np.float32)

    best_user, best_dist = None, float("inf")
    with embeddings_lock:
        for user, ref in db.items():
            try:
                d = cosine_distance(emb, ref)
            except Exception:
                continue
            if d < best_dist:
                best_user, best_dist = user, d

    if best_user and best_dist <= THRESHOLD:
        ok = mark_attendance(best_user, name=best_user, source="Face Login")
        if not ok:
            return jsonify({"ok": False, "error": "Attendance marking failed"}), 500
        return jsonify({"ok": True, "user": best_user, "distance": best_dist, "msg": f"Hello {best_user}, attendance marked!"})
    else:
        return jsonify({"ok": False, "error": "Face not recognized", "distance": best_dist}), 401

@app.route("/motion_detected", methods=["POST", "GET"])
def motion_detected():
    logging.info("🔹 Motion detected — activating camera...")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return jsonify({"ok": False, "error": "Camera not accessible"}), 500

    pytime.sleep(0.8)
    ret, frame = False, None
    for _ in range(10):
        ret, frame = cap.read()
        if ret:
            break
    cap.release()

    if not ret or frame is None:
        return jsonify({"ok": False, "error": "Failed to capture image"}), 500

    frame = cv2.resize(frame, (160, 160))
    temp_path = os.path.join(BASE_DIR, "temp_motion.jpg")
    cv2.imwrite(temp_path, frame)

    try:
        rep = DeepFace.represent(img_path=temp_path, model_name=FACE_MODEL, detector_backend=DETECTOR, enforce_detection=False)
        emb = np.array(rep[0]["embedding"], dtype=np.float32)
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"ok": False, "error": f"Face processing failed: {e}"}), 500

    best_user, best_dist = None, float("inf")
    with embeddings_lock:
        for user, ref in db.items():
            try:
                d = cosine_distance(emb, ref)
            except Exception:
                continue
            if d < best_dist:
                best_user, best_dist = user, d

    if os.path.exists(temp_path):
        os.remove(temp_path)

    if best_user and best_dist <= THRESHOLD:
        ok = mark_attendance(best_user, name=best_user, source="Motion Trigger")
        if not ok:
            return jsonify({"ok": False, "error": "Attendance marking failed"}), 500
        return jsonify({"ok": True, "user": best_user, "distance": best_dist, "msg": f"Motion detected! Hello {best_user}, attendance marked."})
    else:
        return jsonify({"ok": False, "error": "Face not recognized", "distance": best_dist}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
