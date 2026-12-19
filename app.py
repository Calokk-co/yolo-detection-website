
from __future__ import annotations

import csv
import math
import socket
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

# ==================================================
# CONFIGURATION
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8_150epochsV2.pt"

WELD_LINE_CLASS = "weld_bead"
DEFECT_CLASS = "defect"

WELD_CONF_THRESH = 0.60
DEFECT_CONF_THRESH = 0.10
# Five-level rubric thresholds
# Defect ratio is the largest detected defect bounding-box area / combined weld-bead area.


# UDP COMMUNICATION
UDP_IP = "0.0.0.0"
UDP_PORT = 4210
ESP_LISTEN_PORT = 4211
DISCOVERY_PORT = 4212

# Automatically discovered ESP32 IP
esp32_ip = None
esp32_ip_lock = threading.Lock()

CSV_PATH = BASE_DIR / "detection_results.csv"
STUDENT_DB_PATH = BASE_DIR / "students.db"
CAMERA_INDEX = 0  # 0 = built-in webcam, 1 = external webcam (may vary)
ZOOM_FACTOR = 1.2  # Digital zoom: 1.0 = off; try 1.2, 1.5 or 2.0

app = Flask(__name__)

# ==================================================
# YOLO MODEL
# ==================================================
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

# ==================================================
# GOOGLE SHEETS CONNECTION
# ==================================================
sheet = None

try:
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials

    credentials_path = BASE_DIR / "credentials.json"

    if credentials_path.exists():

        scope = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive",
        ]

        creds = ServiceAccountCredentials.from_json_keyfile_name(
            str(credentials_path), scope
        )

        client = gspread.authorize(creds)
        spreadsheet = client.open("Defect Detection Logs")
        sheet = spreadsheet.sheet1

        print("Google Sheets connected:", spreadsheet.title)
        print("Using worksheet:", sheet.title)

    else:
        print("credentials.json not found.")
        print("Google Sheets disabled; CSV remains available.")

except Exception as exc:
    sheet = None
    print("Google Sheets unavailable:", repr(exc))


# ==================================================
# RFID STUDENT REGISTRATION DATABASE
# ==================================================
def init_student_database():
    with sqlite3.connect(STUDENT_DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                uid TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def get_student_name(uid):
    with sqlite3.connect(STUDENT_DB_PATH) as conn:
        row = conn.execute(
            "SELECT name FROM students WHERE uid = ?", (uid,)
        ).fetchone()
    return row[0] if row else None


def list_registered_students():
    with sqlite3.connect(STUDENT_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT uid, name, created_at FROM students ORDER BY name COLLATE NOCASE"
        ).fetchall()
    return [{"uid": r[0], "name": r[1], "created_at": r[2]} for r in rows]


init_student_database()

# ==================================================
# SHARED APPLICATION STATE
# ==================================================
state_lock = threading.RLock()
save_lock = threading.Lock()

cap = None
camera_thread = None
camera_stop_event = threading.Event()

current_frame = None
display_frame = None

freeze_preview = False
camera_online = False

current_tag_id = "WAITING FOR SCAN..."
current_result_data = None

dashboard_state = {
    "student": current_tag_id,
    "grade": "WAITING",
    "defect_count": 0,
    "largest_ratio": "0.0%",
    "concentrated": "-",
    "ratio_points": 0,
    "count_points": 0,
    "concentration_points": 0,
    "total_points": 0,
    "percentage": 0.0,
    "minimum_distance": None,
    "reason": "Scan an RFID card to begin.",
    "status": "SYSTEM STANDBY",
    "camera_online": False,
    "saved": False,
    "pending_uid": None,
}


def update_dashboard(**kwargs):
    with state_lock:
        dashboard_state.update(kwargs)


# ==================================================
# GRADING HELPER FUNCTIONS
# ==================================================
def box_area(box):
    x1, y1, x2, y2 = box[:4]

    return max(0, x2 - x1) * max(0, y2 - y1)


def box_center(box):
    x1, y1, x2, y2 = box[:4]

    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )


def minimum_defect_distance(defect_boxes):
    """Return the minimum centre-to-centre distance between defect boxes."""
    if len(defect_boxes) < 2:
        return None

    centers = [box_center(box) for box in defect_boxes]
    distances = []

    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            x1, y1 = centers[i]
            x2, y2 = centers[j]
            distances.append(math.hypot(x2 - x1, y2 - y1))

    return min(distances) if distances else None


def score_defect_ratio(ratio):
    """Score the largest defect ratio. ratio is a fraction, not a percentage."""
    if ratio <= 0:
        return 5
    elif ratio <= 0.05:
        return 4
    elif ratio <= 0.10:
        return 3
    elif ratio < 0.15:
        return 2
    return 1


def score_defect_count(count):
    if count == 0:
        return 5
    elif count == 1:
        return 4
    elif count == 2:
        return 3
    elif count == 3:
        return 2
    return 1


def score_concentration(distance, defect_count):
    # Concentration cannot be assessed for zero or one defect.
    if defect_count < 2:
        return 5
    if distance is None:
        return 5
    if distance >= 160:
        return 4
    elif distance >= 120:
        return 3
    elif distance >= 80:
        return 2
    return 1


def grade_result(weld_boxes, defect_boxes, frame_w, frame_h):
    """Return the full rubric result as a dictionary."""
    defect_count = len(defect_boxes)

    def error_result(message):
        return {
            "grade": "ERROR",
            "performance": "Inspection Error",
            "reason": message,
            "defect_count": defect_count,
            "largest_ratio": 0.0,
            "concentrated": False,
            "minimum_distance": None,
            "ratio_points": 0,
            "count_points": 0,
            "concentration_points": 0,
            "total_points": 0,
            "percentage": 0.0,
        }

    if len(weld_boxes) < 2:
        return error_result("Both reference weld beads were not detected")

    weld_boxes = sorted(weld_boxes, key=lambda b: b[4], reverse=True)[:2]
    bead_areas = [box_area(box[:4]) for box in weld_boxes]
    weld_area = sum(bead_areas)
    frame_area = frame_w * frame_h

    if any(area <= 0 for area in bead_areas) or weld_area <= 0:
        return error_result("Invalid reference weld-bead area")

    if frame_area <= 0 or weld_area > 0.60 * frame_area:
        return error_result("Unstable weld detection (combined bead area too large)")

    defect_ratios = [box_area(box) / weld_area for box in defect_boxes]
    largest_ratio = max(defect_ratios) if defect_ratios else 0.0
    minimum_distance = minimum_defect_distance(defect_boxes)
    concentrated = minimum_distance is not None and minimum_distance < 80

    ratio_points = score_defect_ratio(largest_ratio)
    count_points = score_defect_count(defect_count)
    concentration_points = score_concentration(minimum_distance, defect_count)
    total_points = ratio_points + count_points + concentration_points
    percentage = (total_points / 15.0) * 100.0

    if percentage >= 80:
        grade, performance = "GRADE 5", "Excellent"
    elif percentage >= 60:
        grade, performance = "GRADE 4", "Very Good"
    elif percentage >= 40:
        grade, performance = "GRADE 3", "Good"
    elif percentage >= 20:
        grade, performance = "GRADE 2", "Fair"
    else:
        grade, performance = "GRADE 1", "Poor"

    reason = (
        f"{performance}. Defect ratio: {ratio_points}/5; "
        f"defect count: {count_points}/5; "
        f"defect concentration: {concentration_points}/5."
    )

    return {
        "grade": grade,
        "performance": performance,
        "reason": reason,
        "defect_count": defect_count,
        "largest_ratio": largest_ratio,
        "concentrated": concentrated,
        "minimum_distance": minimum_distance,
        "ratio_points": ratio_points,
        "count_points": count_points,
        "concentration_points": concentration_points,
        "total_points": total_points,
        "percentage": percentage,
    }


def clamp_roi(x1, y1, x2, y2, frame_w, frame_h):

    return (
        max(0, min(x1, frame_w)),
        max(0, min(y1, frame_h)),
        max(0, min(x2, frame_w)),
        max(0, min(y2, frame_h)),
    )


# ==================================================
# ESP32 UDP COMMUNICATION
# ==================================================

def esp32_discovery_listener():
    global esp32_ip

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    sock.setsockopt(
        socket.SOL_SOCKET,
        socket.SO_REUSEADDR,
        1
    )

    sock.bind(("0.0.0.0", DISCOVERY_PORT))

    print(
        f"ESP32 discovery listener started on UDP port {DISCOVERY_PORT}."
    )

    while True:

        try:

            data, address = sock.recvfrom(1024)

            message = data.decode(
                "utf-8",
                errors="replace"
            ).strip()

            if message == "ESP32_HELLO":

                with esp32_ip_lock:
                    esp32_ip = address[0]

                print(
                    f"ESP32 discovered at {address[0]}:{address[1]}"
                )

                sock.sendto(
                    b"LAPTOP_ACK",
                    address
                )

        except OSError as exc:

            print(
                "ESP32 discovery listener error:",
                repr(exc)
            )

            time.sleep(1)


def send_grade_to_esp(grade):

    try:

        esp_grade = (
            "Error" if grade == "ERROR"
            else grade
        )

        message = f"GRADE:{esp_grade}".encode("utf-8")

        with esp32_ip_lock:
            target_ip = esp32_ip

        if target_ip is None:

            print(
                "ESP32 has not registered yet. Grade was not sent."
            )

            return False

        with socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        ) as sock:

            sock.sendto(
                message,
                (target_ip, ESP_LISTEN_PORT)
            )

        print(
            f"Sent to ESP32 ({target_ip}): {message.decode()}"
        )

        return True

    except Exception as exc:

        print(
            "ESP32 transmission failed:",
            repr(exc)
        )

        return False


def handle_rfid_scan(student_name):

    global current_tag_id
    global current_frame
    global display_frame
    global current_result_data
    global freeze_preview

    with state_lock:

        current_tag_id = student_name

        current_result_data = None
        current_frame = None
        display_frame = None

        # A new student scan starts a fresh inspection session.
        # Resume live camera frames instead of freezing the previous result.
        freeze_preview = False

        dashboard_state.update({

            "student": student_name,
            "grade": "WAITING",
            "defect_count": 0,
            "largest_ratio": "0.0%",
            "concentrated": "-",
            "ratio_points": 0,
            "count_points": 0,
            "concentration_points": 0,
            "total_points": 0,
            "percentage": 0.0,
            "minimum_distance": None,

            "reason": "Upload an image or capture a new welding sample.",

            "status": "RFID SCANNED - WAITING FOR NEW IMAGE",

            "saved": False,

        })

    print("Active student:", student_name)


def rfid_listener():

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    try:

        sock.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1
        )

        sock.bind((UDP_IP, UDP_PORT))

        print(
            f"RFID listener started on UDP port {UDP_PORT}."
        )

        while True:

            data, address = sock.recvfrom(1024)

            msg = data.decode(
                "utf-8",
                errors="replace"
            ).strip()

            print(
                "RFID message:",
                msg,
                "from",
                address
            )

            # ESP32 sends the raw card UID, e.g. "UID:DF 1A F4 C6".
            if msg.upper().startswith("UID:"):
                uid = msg[4:].strip().upper()
                student_name = get_student_name(uid)

                if student_name:
                    handle_rfid_scan(student_name)
                    update_dashboard(pending_uid=None)
                else:
                    update_dashboard(
                        student=f"UNREGISTERED CARD: {uid}",
                        pending_uid=uid,
                        grade="WAITING",
                        reason="New card detected. Register the student name below.",
                        status="UNREGISTERED RFID CARD DETECTED",
                        saved=False,
                    )
                    print("Unregistered RFID UID:", uid)

            # Keep backward compatibility with older ESP32 firmware.
            elif msg in ("Student 1", "Student 2", "Kugan", "Ruben"):
                handle_rfid_scan(msg)
            else:
                print("Unknown RFID message:", repr(msg))

    except OSError as exc:

        print(
            "RFID listener stopped:",
            exc
        )

    finally:

        sock.close()


def send_reset_to_esp():
    """Clear ESP32 RGB/buzzer outputs and unlock RFID after Retake."""
    try:
        with esp32_ip_lock:
            target_ip = esp32_ip
        if target_ip is None:
            print("ESP32 has not registered yet. Reset command was not sent.")
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"RESET", (target_ip, ESP_LISTEN_PORT))
        print("Sent RESET command to ESP32.")
        return True
    except OSError as exc:
        print("ESP32 reset transmission failed:", repr(exc))
        return False


# ==================================================
# CAMERA
# ==================================================

def apply_digital_zoom(frame, zoom_factor=ZOOM_FACTOR):
    """Centre-crop and resize a frame for software-based digital zoom."""
    if zoom_factor <= 1.0:
        return frame

    height, width = frame.shape[:2]
    crop_width = max(1, int(width / zoom_factor))
    crop_height = max(1, int(height / zoom_factor))

    x1 = (width - crop_width) // 2
    y1 = (height - crop_height) // 2
    cropped = frame[y1:y1 + crop_height, x1:x1 + crop_width]

    return cv2.resize(
        cropped,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )


def camera_loop(camera):

    global current_frame
    global display_frame

    while not camera_stop_event.is_set():

        ret, frame = camera.read()

        if not ret:

            time.sleep(0.05)
            continue

        # Apply the same zoom to the preview and the image used for inspection.
        zoomed_frame = apply_digital_zoom(frame)

        with state_lock:

            if not freeze_preview:

                current_frame = zoomed_frame.copy()
                display_frame = zoomed_frame.copy()

        time.sleep(0.01)


def start_camera():

    global cap
    global camera_thread
    global camera_online
    global current_frame
    global display_frame
    global freeze_preview

    with state_lock:

        if cap is not None and camera_online:

            freeze_preview = False

            update_dashboard(
                status="CAMERA ONLINE",
                camera_online=True
            )

            return True, "Camera is already running."

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not camera.isOpened():

        camera.release()

        return (
            False,
            "Cannot open webcam. Check that it is connected and not in use."
        )

    with state_lock:

        cap = camera

        camera_online = True
        freeze_preview = False

        current_frame = None
        display_frame = None

        camera_stop_event.clear()

        dashboard_state.update({

            "camera_online": True,
            "status": "CAMERA ONLINE",

        })

    camera_thread = threading.Thread(
        target=camera_loop,
        args=(camera,),
        daemon=True
    )

    camera_thread.start()

    return True, "Camera started."


def stop_camera():

    global cap
    global camera_online
    global current_frame
    global display_frame

    camera_stop_event.set()

    thread = camera_thread

    if thread and thread.is_alive():

        thread.join(timeout=2)

    with state_lock:

        camera = cap

        cap = None
        camera_online = False

        current_frame = None
        display_frame = None

        dashboard_state.update({

            "camera_online": False,
            "status": "SYSTEM STANDBY",

        })

    if camera is not None:

        camera.release()

    return True, "Camera stopped."


def retake_preview():

    global freeze_preview
    global current_frame
    global display_frame
    global current_result_data
    global current_tag_id

    with state_lock:

        current_result_data = None
        current_tag_id = "WAITING FOR SCAN..."

        freeze_preview = False

        dashboard_state.update({

            "student": current_tag_id,
            "pending_uid": None,
            "grade": "WAITING",
            "defect_count": 0,
            "largest_ratio": "0.0%",
            "concentrated": "-",
            "ratio_points": 0,
            "count_points": 0,
            "concentration_points": 0,
            "total_points": 0,
            "percentage": 0.0,
            "minimum_distance": None,
            "reason": "-",
            "saved": False,

            "status": "CAMERA ONLINE" if camera_online else "SYSTEM STANDBY",

        })

        # Always discard the previous inspection image. If the camera is
        # online, camera_loop will populate a fresh live frame immediately.
        current_frame = None
        display_frame = None

    # Retake is the only action that clears the ESP32 outputs and unlocks RFID.
    send_reset_to_esp()

    return True, "Inspection reset. Scan a matric card to begin."


def video_stream():

    while True:

        with state_lock:

            frame = (
                display_frame.copy()
                if display_frame is not None
                else None
            )

        # Display a centred waiting message when no image is available
        if frame is None:

            frame = np.zeros((480, 640, 3), dtype=np.uint8)

            text = "WAITING FOR WELDING SAMPLE"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.85
            thickness = 2

            (text_width, text_height), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )

            # Calculate centre position
            x = (frame.shape[1] - text_width) // 2
            y = (frame.shape[0] + text_height) // 2

            # Draw the text
            cv2.putText(
                frame,
                text,
                (x, y),
                font,
                font_scale,
                (220, 230, 240),
                thickness,
                cv2.LINE_AA,
            )

        # Encode frame into JPEG
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        )

        # Send frame to browser
        if ok:

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + encoded.tobytes()
                + b"\r\n"
            )

        time.sleep(0.05)


# ==================================================
# CAPTURE AND EVALUATE
# ==================================================

def capture_and_evaluate():

    global current_result_data
    global display_frame
    global freeze_preview

    with state_lock:

        if current_frame is None:

            return (
                False,
                "No image available. Start the camera or upload an image first."
            )

        frame = current_frame.copy()

        freeze_preview = True

    frame_h, frame_w = frame.shape[:2]

    try:

        result = model.predict(
            source=frame,
            conf=0.10,
            verbose=False
        )[0]

    except Exception as exc:

        print("Detection error:", exc)

        return False, f"Detection error: {exc}"

    weld_boxes = []
    defect_boxes = []

    for box in result.boxes:

        cls_id = int(box.cls[0])

        class_name = str(
            result.names[cls_id]
        ).lower().strip()

        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        if (
            class_name == WELD_LINE_CLASS
            and confidence >= WELD_CONF_THRESH
        ):

            weld_boxes.append(
                (x1, y1, x2, y2, confidence)
            )

        elif (
            class_name == DEFECT_CLASS
            and confidence >= DEFECT_CONF_THRESH
        ):

            defect_boxes.append(
                (x1, y1, x2, y2)
            )

    grading = grade_result(
        weld_boxes,
        defect_boxes,
        frame_w,
        frame_h
    )

    grade = grading["grade"]
    reason = grading["reason"]
    defect_count = grading["defect_count"]
    largest_ratio = grading["largest_ratio"]
    concentrated = grading["concentrated"]

    # Send the exact five-level grade to ESP32.
    # ESP32 selects the matching RGB colour and beeps once
    # to confirm that grading is complete.
    send_grade_to_esp(grade)

    result_data = {
        "DateTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "TagID": current_tag_id,
        "DefectCount": defect_count,
        "LargestRatio": f"{largest_ratio * 100:.2f}%",
        "Concentrated": "Yes" if concentrated else "No",
        "MinimumDistancePx": (
            round(grading["minimum_distance"], 2)
            if grading["minimum_distance"] is not None else "N/A"
        ),
        "RatioPoints": grading["ratio_points"],
        "CountPoints": grading["count_points"],
        "ConcentrationPoints": grading["concentration_points"],
        "TotalPoints": grading["total_points"],
        "PercentageScore": f"{grading['percentage']:.2f}%",
        "Grade": grade,
        "PerformanceLevel": grading["performance"],
        "Reason": reason,
    }

    annotated = result.plot()

    with state_lock:

        current_result_data = result_data

        display_frame = annotated.copy()

        dashboard_state.update({

            "student": current_tag_id,

            "grade": grade.upper(),

            "defect_count": defect_count,

            "largest_ratio": f"{largest_ratio * 100:.1f}%",

            "concentrated": (
                "YES" if concentrated else "NO"
            ),
            "ratio_points": grading["ratio_points"],
            "count_points": grading["count_points"],
            "concentration_points": grading["concentration_points"],
            "total_points": grading["total_points"],
            "percentage": round(grading["percentage"], 2),
            "minimum_distance": (
                round(grading["minimum_distance"], 2)
                if grading["minimum_distance"] is not None else None
            ),

            "reason": reason,

            "status": f"INSPECTION COMPLETE - {grade.upper()}",

            "saved": False,

        })

    print(
        "Inspection result:",
        result_data
    )

    return True, "Inspection completed."


# ==================================================
# SAVE CSV AND GOOGLE SHEETS
# ==================================================

def save_result():

    with state_lock:

        if current_result_data is None:

            return (
                False,
                "No inspection result to save. Capture or upload an image first."
            )

        result_data = dict(current_result_data)

    try:

        with save_lock:

            file_exists = (
                CSV_PATH.exists()
                and CSV_PATH.stat().st_size > 0
            )

            with open(
                CSV_PATH,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(result_data.keys())
                )

                if not file_exists:

                    writer.writeheader()

                writer.writerow(result_data)

    except Exception as exc:

        return False, f"Could not save CSV: {exc}"

    if sheet is not None:

        try:

            row = [
                result_data[key]
                for key in result_data.keys()
            ]

            sheet.append_row(
                row,
                value_input_option="USER_ENTERED"
            )

            message = "Saved to CSV and Google Sheets."

            print(
                "Google Sheets row added:",
                row
            )

        except Exception as exc:

            print(
                "Google Sheets append failed:",
                repr(exc)
            )

            update_dashboard(
                status="SAVED LOCALLY; GOOGLE SHEETS FAILED",
                saved=True
            )

            return (
                True,
                f"Saved to CSV, but Google Sheets failed: {exc}"
            )

    else:

        message = "Saved to CSV. Google Sheets is not connected."

    update_dashboard(
        status="INSPECTION DATA SAVED",
        saved=True
    )

    return True, message


# ==================================================
# FLASK ROUTES
# ==================================================

@app.route("/")
def index():

    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    response = Response(
        video_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.route("/api/status")
def api_status():

    with state_lock:

        payload = dict(dashboard_state)

    return jsonify(payload)


@app.route("/api/students", methods=["GET"])
def api_students():
    return jsonify({"ok": True, "students": list_registered_students()})


@app.route("/api/students/register", methods=["POST"])
def api_register_student():
    data = request.get_json(silent=True) or {}
    uid = str(data.get("uid", "")).strip().upper()
    name = str(data.get("name", "")).strip()

    if not uid or not name:
        return jsonify({"ok": False, "message": "Card UID and student name are required."}), 400
    if len(name) > 80 or len(uid) > 80:
        return jsonify({"ok": False, "message": "UID or student name is too long."}), 400

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with sqlite3.connect(STUDENT_DB_PATH) as conn:
            conn.execute(
                "INSERT INTO students (uid, name, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT(uid) DO UPDATE SET name = excluded.name",
                (uid, name, created_at),
            )
    except sqlite3.Error as exc:
        return jsonify({"ok": False, "message": f"Could not save student: {exc}"}), 500

    update_dashboard(
        student=name,
        pending_uid=None,
        status="STUDENT REGISTERED - READY FOR INSPECTION",
        reason=f"{name} is registered. Scan the card again to start an inspection."
    )
    return jsonify({"ok": True, "message": f"{name} registered successfully."})


@app.route("/api/camera/start", methods=["POST"])
def api_camera_start():

    ok, message = start_camera()

    return jsonify({
        "ok": ok,
        "message": message
    }), (200 if ok else 400)


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():

    ok, message = stop_camera()

    return jsonify({
        "ok": ok,
        "message": message
    })


@app.route("/api/capture", methods=["POST"])
def api_capture():

    ok, message = capture_and_evaluate()

    return jsonify({
        "ok": ok,
        "message": message
    }), (200 if ok else 400)


@app.route("/api/upload", methods=["POST"])
def api_upload():

    global current_frame
    global display_frame
    global freeze_preview

    uploaded = request.files.get("image")

    if uploaded is None or uploaded.filename == "":

        return jsonify({
            "ok": False,
            "message": "Choose an image first."
        }), 400

    raw = uploaded.read()

    image_array = np.frombuffer(
        raw,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:

        return jsonify({
            "ok": False,
            "message": "Unable to load the selected image."
        }), 400

    with state_lock:

        current_frame = frame.copy()
        display_frame = frame.copy()

        freeze_preview = True

    ok, message = capture_and_evaluate()

    return jsonify({
        "ok": ok,
        "message": message
    }), (200 if ok else 400)


@app.route("/api/retake", methods=["POST"])
def api_retake():

    ok, message = retake_preview()

    return jsonify({
        "ok": ok,
        "message": message
    })


@app.route("/api/save", methods=["POST"])
def api_save():

    ok, message = save_result()

    return jsonify({
        "ok": ok,
        "message": message
    }), (200 if ok else 400)


@app.route("/api/shutdown", methods=["POST"])
def api_shutdown():

    stop_camera()

    return jsonify({

        "ok": True,

        "message": (
            "Camera stopped. You can close this browser tab "
            "and stop the Flask process in the terminal with Ctrl+C."
        ),

    })


# ==================================================
# START APPLICATION
# ==================================================

if __name__ == "__main__":

    listener = threading.Thread(
        target=rfid_listener,
        daemon=True
    )

    listener.start()

    discovery_thread = threading.Thread(
        target=esp32_discovery_listener,
        daemon=True
    )

    discovery_thread.start()

    print("\n==============================================")

    print(" AI WELDING INSPECTION WEB DASHBOARD")

    print(" Open: http://127.0.0.1:5000")

    print(" RFID UDP listener: port 4210")

    print(" ESP32 grade messages: port 4211")

    print(" ESP32 discovery: port 4212")

    print("==============================================\n")

    try:

        app.run(
            host="0.0.0.0",
            port=5000,
            debug=False,
            threaded=True
        )

    finally:

        stop_camera()
