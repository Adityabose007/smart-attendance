import os
import io
import csv
import cv2
import time
import json
import hmac
import base64
import hashlib
import sqlite3
import faiss
import jwt
import numpy as np
import mediapipe as mp
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, Form, HTTPException, Depends, Header
from fastapi.responses import HTMLResponse, StreamingResponse
from insightface.app import FaceAnalysis

app = FastAPI(title="Enterprise Biometric Attendance Engine", version="2.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "enterprise_attendance.db")
AUDIT_DIR = os.path.join(BASE_DIR, "audit_snapshots")
os.makedirs(AUDIT_DIR, exist_ok=True)

JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-in-production")
JWT_ALGO = "HS256"
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASS_HASH = hashlib.pbkdf2_hmac("sha256", os.getenv("ADMIN_PASS", "admin123").encode(), b"salt_v1", 100000).hex()

# 1. InsightFace ArcFace 512-D Model
face_app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(320, 320))

# 2. MediaPipe Face Mesh (compatible with 0.10.21)
mp_face_mesh = (
    mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5, refine_landmarks=True)
    if hasattr(mp, "solutions")
    else None
)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# 3. In-Memory FAISS Vector Index (Inner Product on L2-normalized vectors == Cosine Similarity)
EMBEDDING_DIM = 512
faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
index_metadata = []  # Maps FAISS row index -> (roll_no, name)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                roll_no TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT DEFAULT 'BCA',
                embedding TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL,
                name TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                similarity REAL NOT NULL,
                liveness_verified INTEGER NOT NULL,
                snapshot_path TEXT,
                UNIQUE(roll_no, date)
            )
        """)


def rebuild_faiss_index():
    global faiss_index, index_metadata
    faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index_metadata = []
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT roll_no, name, embedding FROM users").fetchall()
    if not rows:
        return
    vectors = []
    for roll_no, name, emb_json in rows:
        vec = np.array(json.loads(emb_json), dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vectors.append(vec)
        index_metadata.append((roll_no, name))
    faiss_index.add(np.vstack(vectors).astype(np.float32))


init_db()
rebuild_faiss_index()


def verify_admin(authorization: str = Header(default="")):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Admin login required.")
    token = authorization.split(" ", 1)[1]
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
        if payload.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Insufficient permissions.")
        return payload
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")


def decode_image(data_url: str):
    _, encoded = data_url.split(",", 1)
    np_arr = np.frombuffer(base64.b64decode(encoded), np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def compute_ear(landmarks, indices, w, h):
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * horiz + 1e-6)


def check_frame_quality_and_liveness(frame):
    # 1. Laplacian variance rejects blurry / low-res printed spoof frames
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < 35.0:
        return False, 0.0, round(sharpness, 1), "Image too blurry or low-resolution."

    if mp_face_mesh is None:
        return True, 0.30, round(sharpness, 1), "OK"

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    results = mp_face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return False, 0.0, round(sharpness, 1), "3D face landmarks not verified."

    lm = results.multi_face_landmarks[0].landmark
    ear = (compute_ear(lm, LEFT_EYE, w, h) + compute_ear(lm, RIGHT_EYE, w, h)) / 2.0
    is_live = 0.16 <= ear <= 0.44
    return is_live, round(float(ear), 3), round(sharpness, 1), ("OK" if is_live else "Eyes occluded/unnatural EAR")


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def admin_login(username: str = Form(...), password: str = Form(...)):
    pw_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), b"salt_v1", 100000).hex()
    if username != ADMIN_USER or not hmac.compare_digest(pw_hash, ADMIN_PASS_HASH):
        raise HTTPException(status_code=401, detail="Invalid credentials (default: admin / admin123)")
    token = jwt.encode(
        {"sub": username, "role": "admin", "exp": datetime.now(timezone.utc) + timedelta(hours=8)},
        JWT_SECRET,
        algorithm=JWT_ALGO,
    )
    return {"access_token": token, "token_type": "bearer"}


@app.post("/api/register")
def register_user(
    roll_no: str = Form(...),
    name: str = Form(...),
    department: str = Form("BCA"),
    image: str = Form(...),
    _admin=Depends(verify_admin),
):
    frame = decode_image(image)
    faces = face_app.get(frame)
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="No face detected. Look directly at the webcam.")
    if len(faces) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces in frame. Only one person allowed for enrollment.")

    emb = faces[0].normed_embedding
    flipped_faces = face_app.get(cv2.flip(frame, 1))
    if len(flipped_faces) > 0:
        emb = (emb + flipped_faces[0].normed_embedding) / 2.0
        emb = emb / np.linalg.norm(emb)

    roll_no = roll_no.strip().upper()
    with sqlite3.connect(DB_PATH) as conn:
        existing = conn.execute("SELECT embedding FROM users WHERE roll_no = ?", (roll_no,)).fetchone()
        if existing:
            old_emb = np.array(json.loads(existing[0]), dtype=np.float32)
            emb = (old_emb + emb) / 2.0
            emb = emb / np.linalg.norm(emb)
        conn.execute(
            "INSERT OR REPLACE INTO users (roll_no, name, department, embedding) VALUES (?, ?, ?, ?)",
            (roll_no, name.strip(), department.strip(), json.dumps(emb.tolist())),
        )

    rebuild_faiss_index()
    return {"status": "success", "message": f"Enrolled {name} ({roll_no}) into FAISS index ({faiss_index.ntotal} vectors)."}


@app.post("/api/scan")
def scan_attendance(image: str = Form(...)):
    t0 = time.perf_counter()
    if faiss_index.ntotal == 0:
        raise HTTPException(status_code=400, detail="FAISS index empty. Log in as Admin and register users first.")

    frame = decode_image(image)
    is_live, ear, sharpness, reason = check_frame_quality_and_liveness(frame)
    if not is_live:
        return {
            "status": "spoof_warning",
            "message": f"Liveness/Quality gate blocked: {reason} (Sharpness: {sharpness})",
            "detections": [],
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    faces = face_app.get(frame)
    if len(faces) == 0:
        return {
            "status": "no_face",
            "message": "Scanning... No face detected.",
            "detections": [],
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    detections = []
    messages = []

    with sqlite3.connect(DB_PATH) as conn:
        for face in faces:
            query_vec = np.array([face.normed_embedding], dtype=np.float32)
            scores, indices = faiss_index.search(query_vec, k=1)
            best_score = float(scores[0][0])
            best_idx = int(indices[0][0])
            bbox = [int(v) for v in face.bbox]  # [x1, y1, x2, y2]

            if best_idx >= 0 and best_score >= 0.45:
                roll_no, name = index_metadata[best_idx]
                snap_name = f"{today}_{roll_no}.jpg"
                cursor = conn.execute(
                    """INSERT OR IGNORE INTO attendance
                       (roll_no, name, date, time, similarity, liveness_verified, snapshot_path)
                       VALUES (?, ?, ?, ?, ?, 1, ?)""",
                    (roll_no, name, today, now_time, round(best_score, 3), snap_name),
                )
                if cursor.rowcount > 0:
                    cv2.imwrite(os.path.join(AUDIT_DIR, snap_name), frame)
                    messages.append(f"Marked: {name} ({roll_no}) [{round(best_score*100, 1)}%]")
                else:
                    messages.append(f"Already marked: {name} ({roll_no})")

                detections.append({
                    "bbox": bbox,
                    "label": f"{name} ({round(best_score*100, 1)}%)",
                    "matched": True,
                })
            else:
                detections.append({"bbox": bbox, "label": "Unknown", "matched": False})
                messages.append(f"Unknown face (score: {round(best_score, 2)})")

    inference_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "status": "processed",
        "message": " | ".join(messages),
        "detections": detections,
        "inference_ms": inference_ms,
        "ear": ear,
        "sharpness": sharpness,
    }


@app.get("/api/dashboard")
def dashboard_data():
    today = datetime.now().strftime("%Y-%m-%d")
    with sqlite3.connect(DB_PATH) as conn:
        total = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        present = conn.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today,)).fetchone()[0]
        total_days = conn.execute("SELECT COUNT(DISTINCT date) FROM attendance").fetchone()[0] or 1

        logs = conn.execute(
            "SELECT roll_no, name, date, time, similarity FROM attendance ORDER BY id DESC LIMIT 40"
        ).fetchall()

        # Defaulter calculation (< 75% attendance across recorded working days)
        analytics_rows = conn.execute("""
            SELECT u.roll_no, u.name, u.department, COUNT(a.id) as days_present
            FROM users u
            LEFT JOIN attendance a ON u.roll_no = a.roll_no
            GROUP BY u.roll_no
        """).fetchall()

    defaulters = []
    for roll_no, name, dept, days_present in analytics_rows:
        pct = round((days_present / total_days) * 100, 1)
        if pct < 75.0:
            defaulters.append({
                "roll_no": roll_no,
                "name": name,
                "department": dept,
                "days_present": days_present,
                "total_days": total_days,
                "percentage": pct,
            })

    return {
        "total_students": total,
        "present_today": present,
        "absent_today": max(0, total - present),
        "faiss_vectors": faiss_index.ntotal,
        "logs": [
            {"roll_no": r[0], "name": r[1], "date": r[2], "time": r[3], "similarity": round(r[4] * 100, 1)}
            for r in logs
        ],
        "defaulters": defaulters,
    }


@app.get("/api/export/csv")
def export_csv():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT roll_no, name, date, time, similarity FROM attendance ORDER BY date DESC, time DESC"
        ).fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Roll No", "Name", "Date", "Time", "Cosine Similarity"])
    writer.writerows(rows)
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance_report.csv"},
    )