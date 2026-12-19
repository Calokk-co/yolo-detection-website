from ultralytics import YOLO
import customtkinter as ctk
from tkinter import messagebox, filedialog
from PIL import Image
import cv2, math, csv, socket, threading
from datetime import datetime
from pathlib import Path

# Google Sheets connection. Keep credentials.json beside this Python file.
sheet = None
try:
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials

    scope = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive",
    ]
    BASE_DIR = Path(__file__).resolve().parent
    CREDENTIALS_PATH = BASE_DIR / "credentials.json"
    creds = ServiceAccountCredentials.from_json_keyfile_name(
        str(CREDENTIALS_PATH), scope
    )
    client = gspread.authorize(creds)
    spreadsheet = client.open("Defect Detection Logs")
    sheet = spreadsheet.sheet1
    print("Google Sheets connected:", spreadsheet.title)
    print("Using worksheet:", sheet.title)
except Exception as e:
    sheet = None
    print("Google Sheets unavailable. Local CSV only:", repr(e))

# ==================================================
# CONFIGURATION
# ==================================================
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "yolov8_v2.pt")
WELD_LINE_CLASS, DEFECT_CLASS = "weld_bead", "defect"
WELD_CONF_THRESH, DEFECT_CONF_THRESH = 0.60, 0.10
LARGE_DEFECT_RATIO, CONCENTRATION_DISTANCE = 0.15, 80
UDP_IP, UDP_PORT, ESP_LISTEN_PORT = "0.0.0.0", 4210, 4211

model = YOLO(MODEL_PATH)
cap, current_frame, current_result_data = None, None, None
freeze_preview, current_tag_id, camera_after_id = False, "WAITING FOR SCAN...", None

# ==================================================
# HELPER FUNCTIONS
# ==================================================
def box_area(box):
    x1, y1, x2, y2 = box[:4]
    return max(0, x2 - x1) * max(0, y2 - y1)

def box_center(box):
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def is_concentrated(defect_boxes):
    if len(defect_boxes) < 2: return False
    centers = [box_center(box) for box in defect_boxes]
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            x1, y1 = centers[i]
            x2, y2 = centers[j]
            if math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) < CONCENTRATION_DISTANCE: return True
    return False

def clamp_roi(x1, y1, x2, y2, frame_w, frame_h):
    return (max(0, min(x1, frame_w)), max(0, min(y1, frame_h)), max(0, min(x2, frame_w)), max(0, min(y2, frame_h)))

def send_grade_to_esp(grade):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.sendto(f"GRADE:{grade}".encode("utf-8"), ("255.255.255.255", ESP_LISTEN_PORT))
    except Exception as e: print("ESP32 transmission failed:", e)

# ==================================================
# GRADING LOGIC
# ==================================================
def grade_result(weld_boxes, defect_boxes, frame_w, frame_h):
    """Grade one sample containing two separate weld beads.

    The reference area is the sum of the two individual weld-bead
    bounding-box areas, not one large rectangle around both beads.
    """
    # Each sample is expected to contain two weld beads.
    if len(weld_boxes) < 2:
        return (
            "ERROR",
            "Both reference weld beads were not detected",
            len(defect_boxes),
            0.0,
            False,
        )

    # Keep the two highest-confidence weld-bead detections.
    weld_boxes = sorted(weld_boxes, key=lambda b: b[4], reverse=True)[:2]

    # Calculate the area of each bead separately, then add the areas.
    bead_areas = [box_area(box[:4]) for box in weld_boxes]
    weld_area = sum(bead_areas)
    frame_area = frame_w * frame_h

    if any(area <= 0 for area in bead_areas) or weld_area <= 0:
        return (
            "ERROR",
            "Invalid reference weld-bead area",
            len(defect_boxes),
            0.0,
            False,
        )

    if weld_area > 0.60 * frame_area:
        return (
            "ERROR",
            "Unstable weld detection (combined bead area too large)",
            len(defect_boxes),
            0.0,
            False,
        )

    defect_count = len(defect_boxes)
    concentrated = is_concentrated(defect_boxes)

    # Good is assigned only after confirming both weld beads were detected.
    if defect_count == 0:
        return ("Good", "Both weld beads detected; no defect detected", 0, 0.0, False)

    # Compare each defect bounding-box area with the sum of both bead areas.
    defect_ratios = [box_area(box) / weld_area for box in defect_boxes]
    largest_ratio = max(defect_ratios)

    if largest_ratio >= LARGE_DEFECT_RATIO:
        return ("Reject", "Large defect detected (ratio >= 15%)", defect_count, largest_ratio, concentrated)
    if concentrated:
        return ("Reject", "Concentrated defects detected (distance < 80 pixels)", defect_count, largest_ratio, concentrated)
    if defect_count > 3:
        return ("Reject", "Many scattered defects detected (more than 3)", defect_count, largest_ratio, concentrated)

    return ("Acceptable", "Minor scattered defects detected", defect_count, largest_ratio, concentrated)

# ==================================================
# IMAGE DISPLAY & CAMERA FUNCTIONS
# ==================================================
def show_image(frame_rgb):
    img = Image.fromarray(frame_rgb)
    img.thumbnail((580, 380))
    display_image = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
    camera_label.configure(image=display_image, text="")
    camera_label.image = display_image

def start_camera():
    global cap, freeze_preview
    if cap is not None:
        freeze_preview = False; update_camera_preview()
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release(); cap = None
        messagebox.showerror("Camera Error", "Cannot open webcam.")
        return
    freeze_preview = False
    status_indicator.configure(text="● CAMERA ONLINE", text_color="#00CC66")
    update_camera_preview()

def update_camera_preview():
    global current_frame, camera_after_id
    if cap is None or freeze_preview:
        camera_after_id = None
        return
    ret, frame = cap.read()
    if ret:
        current_frame = frame.copy()
        show_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    camera_after_id = root.after(20, update_camera_preview)

def upload_image():
    global current_frame, freeze_preview
    file_path = filedialog.askopenfilename(title="Select Welding Sample", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
    if not file_path: return
    frame = cv2.imread(file_path)
    if frame is None:
        messagebox.showerror("Image Error", "Unable to load the selected image.")
        return
    current_frame, freeze_preview = frame.copy(), True
    status_indicator.configure(text="● IMAGE LOADED", text_color="#3399FF")
    capture_and_evaluate()

# ==================================================
# CAPTURE AND EVALUATE
# ==================================================
def capture_and_evaluate():
    global current_result_data, freeze_preview
    if current_frame is None:
        messagebox.showwarning("No Image", "Start the camera or upload an image first.")
        return
    freeze_preview = True
    frame = current_frame.copy()
    frame_h, frame_w = frame.shape[:2]

    try: result = model.predict(source=frame, conf=0.10, verbose=False)[0]
    except Exception as e:
        messagebox.showerror("Detection Error", str(e))
        return

    weld_boxes, defect_boxes = [], []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        class_name = str(result.names[cls_id]).lower().strip()
        confidence, (x1, y1, x2, y2) = float(box.conf[0]), box.xyxy[0].tolist()

        if class_name == WELD_LINE_CLASS and confidence >= WELD_CONF_THRESH: weld_boxes.append((x1, y1, x2, y2, confidence))
        elif class_name == DEFECT_CLASS and confidence >= DEFECT_CONF_THRESH: defect_boxes.append((x1, y1, x2, y2))

    grade, reason, defect_count, largest_ratio, concentrated = grade_result(weld_boxes, defect_boxes, frame_w, frame_h)
    send_grade_to_esp(grade)

    current_result_data = {
        "DateTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "TagID": current_tag_id, "DefectCount": defect_count,
        "LargestRatio": f"{largest_ratio * 100:.2f}%",
        "Concentrated": "Yes" if concentrated else "No",
        "Grade": grade, "Reason": reason
    }

    rfid_var.set(current_tag_id)
    defect_var.set(str(defect_count))
    ratio_text_var.set(f"{largest_ratio * 100:.1f}%")
    ratio_bar.set(min(largest_ratio / LARGE_DEFECT_RATIO, 1.0))
    conc_var.set("YES" if concentrated else "NO")
    grade_var.set(grade.upper())
    reason_var.set(reason)

    color = "#00CC66" if grade == "Good" else "#3399FF" if grade == "Acceptable" else "#FF3333" if grade in ("Reject", "ERROR") else "#AAAAAA"
    grade_var_label.configure(text_color=color)
    grade_box.configure(border_color=color)
    ratio_bar.configure(progress_color=color)
    show_image(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))

# ==================================================
# RETAKE, SHUTDOWN & SAVE
# ==================================================
def retake_preview():
    global freeze_preview
    grade_var.set("WAITING"); grade_var_label.configure(text_color="#555555")
    grade_box.configure(border_color="#333333"); ratio_bar.set(0)
    ratio_text_var.set("0.0%"); defect_var.set("0")
    conc_var.set("-"); reason_var.set("-")

    if cap is not None:
        freeze_preview = False; update_camera_preview()
    else:
        camera_label.configure(image="", text="CAMERA OFFLINE"); camera_label.image = None

def stop_camera():
    global cap, freeze_preview, camera_after_id
    freeze_preview = True
    if camera_after_id is not None:
        try: root.after_cancel(camera_after_id)
        except Exception: pass
        camera_after_id = None
    if cap is not None:
        cap.release(); cap = None
    camera_label.configure(image="", text="CAMERA OFFLINE"); camera_label.image = None
    status_indicator.configure(text="○ SYSTEM STANDBY", text_color="#777777")

def save_result():
    """Save the current inspection to CSV and, if connected, Google Sheets."""
    if current_result_data is None:
        messagebox.showwarning(
            "No Result", "Capture or upload an image first."
        )
        return

    # Save locally first. Use the same folder as this Python script.
    csv_path = BASE_DIR / "detection_results.csv"
    try:
        file_exists = csv_path.exists() and csv_path.stat().st_size > 0
        with open(csv_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(current_result_data.keys())
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow(current_result_data)
    except Exception as e:
        messagebox.showerror("File Error", f"Could not save CSV:\n{e}")
        return

    # Send the inspection as one new row to Google Sheets.
    if sheet is not None:
        try:
            row = [current_result_data[key] for key in current_result_data.keys()]
            sheet.append_row(row, value_input_option="USER_ENTERED")
            status_indicator.configure(
                text="✓ SAVED LOCALLY AND TO GOOGLE SHEETS",
                text_color="#3399FF",
            )
            print("Google Sheets row added:", row)
            messagebox.showinfo(
                "Saved",
                "Inspection saved to detection_results.csv and Google Sheets."
            )
        except Exception as e:
            status_indicator.configure(
                text="✓ SAVED LOCALLY; GOOGLE SHEETS FAILED",
                text_color="#AAAAAA",
            )
            print("Google Sheets append failed:", repr(e))
            messagebox.showwarning(
                "Google Sheets Error",
                "CSV was saved, but Google Sheets could not be updated.\n\n"
                f"Error: {e}\n\n"
                "Check the Python terminal for details."
            )
    else:
        status_indicator.configure(
            text="✓ SAVED LOCALLY; GOOGLE SHEETS NOT CONNECTED",
            text_color="#AAAAAA",
        )
        messagebox.showwarning(
            "Google Sheets Not Connected",
            "The inspection was saved to CSV only.\n"
            "Check the Python terminal for the Google Sheets startup error."
        )

# ==================================================
# RFID LISTENER
# ==================================================

def handle_rfid_scan(tag_data):
    global current_tag_id, current_frame, current_result_data
    global freeze_preview

    # Store the newly scanned RFID card
    current_tag_id = tag_data
    rfid_var.set(current_tag_id)

    # Clear the previous inspection result
    current_result_data = None

    # Require a new image for the new RFID card
    current_frame = None
    freeze_preview = True

    # Reset the GUI
    defect_var.set("0")
    ratio_text_var.set("0.0%")
    ratio_bar.set(0)
    conc_var.set("-")
    grade_var.set("WAITING")
    reason_var.set("Upload an image for this student.")

    grade_var_label.configure(text_color="#555555")
    grade_box.configure(border_color="#333333")

    # Clear the old uploaded image from the preview
    camera_label.configure(
        image=None,
        text="NEW RFID SCANNED\n\nUpload the new welding sample"
    )
    camera_label.image = None

    status_indicator.configure(
        text="RFID SCANNED - WAITING FOR NEW IMAGE",
        text_color="#3399FF"
    )

def rfid_listener():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((UDP_IP, UDP_PORT))

        while True:
            data, _ = sock.recvfrom(1024)
            msg = data.decode("utf-8").strip()

            if msg in ("Student 1", "Student 2"):
                print("RFID Student Detected:", msg)
                root.after(0, handle_rfid_scan, msg)

            else:
                print("Unknown RFID:", msg)

    except OSError as e:
        print("RFID listener stopped:", e)

    finally:
        sock.close()

def on_close():
    stop_camera()
    root.destroy()

# ==================================================
# GUI
# ==================================================
root = ctk.CTk()
root.title("Arc Welding Inspection System")
root.geometry("1150x800")
root.protocol("WM_DELETE_WINDOW", on_close)

header_frame = ctk.CTkFrame(root, fg_color="#1a1a1a", corner_radius=0, height=60)
header_frame.pack(fill="x", side="top")
header_frame.pack_propagate(False)
ctk.CTkLabel(header_frame, text="AI WELDING INSPECTION TERMINAL", font=ctk.CTkFont(size=22, weight="bold", family="Courier")).pack(pady=15)

btn_frame = ctk.CTkFrame(root, fg_color="transparent")
btn_frame.pack(pady=12)
ctk.CTkButton(btn_frame, text="▶ START CAMERA", command=start_camera).grid(row=0, column=0, padx=5, pady=5)
ctk.CTkButton(btn_frame, text="⛶ MANUAL CAPTURE", command=capture_and_evaluate, fg_color="#444444").grid(row=0, column=1, padx=5, pady=5)
ctk.CTkButton(btn_frame, text="📁 UPLOAD IMAGE", command=upload_image, fg_color="#7B61FF", hover_color="#6248DD").grid(row=0, column=2, padx=5, pady=5)
ctk.CTkButton(btn_frame, text="↺ RETAKE", command=retake_preview, fg_color="#444444").grid(row=0, column=3, padx=5, pady=5)
ctk.CTkButton(btn_frame, text="💾 SAVE DATA", command=save_result, fg_color="#3399FF").grid(row=0, column=4, padx=5, pady=5)
ctk.CTkButton(btn_frame, text="⏹ SHUTDOWN", command=stop_camera, fg_color="#CC3333", hover_color="#AA2222").grid(row=0, column=5, padx=5, pady=5)

content_frame = ctk.CTkFrame(root, fg_color="transparent")
content_frame.pack(pady=10, fill="both", expand=True)

camera_frame = ctk.CTkFrame(content_frame, corner_radius=15, border_width=2, border_color="#333333")
camera_frame.pack(side="left", padx=20, fill="y")
camera_label = ctk.CTkLabel(camera_frame, text="CAMERA OFFLINE\n\nUpload an image or start camera", width=580, height=380, font=ctk.CTkFont(size=20, weight="bold"), text_color="#777777")
camera_label.pack(padx=10, pady=15, expand=True)

info_frame = ctk.CTkFrame(content_frame, width=420, fg_color="transparent")
info_frame.pack(side="right", padx=20, fill="y")
info_frame.pack_propagate(False)

rfid_card = ctk.CTkFrame(info_frame, fg_color="#222222", corner_radius=10)
rfid_card.pack(fill="x", pady=(0, 10))
ctk.CTkLabel(rfid_card, text="STUDENT NAME", text_color="#888888").pack(pady=(8, 0))
rfid_var = ctk.StringVar(value="WAITING FOR SCAN...")
ctk.CTkLabel(rfid_card, textvariable=rfid_var, font=ctk.CTkFont(size=16, family="Courier", weight="bold"), text_color="#3399FF").pack(pady=(0, 8))

grade_box = ctk.CTkFrame(info_frame, fg_color="#1a1a1a", corner_radius=15, border_width=3, border_color="#333333")
grade_box.pack(fill="x", pady=10)
ctk.CTkLabel(grade_box, text="FINAL EVALUATION", text_color="#888888").pack(pady=(10, 0))
grade_var = ctk.StringVar(value="WAITING")
grade_var_label = ctk.CTkLabel(grade_box, textvariable=grade_var, font=ctk.CTkFont(size=34, weight="bold"), text_color="#555555")
grade_var_label.pack(pady=(0, 10))

metrics_frame = ctk.CTkFrame(info_frame, fg_color="transparent")
metrics_frame.pack(fill="x", pady=5)
count_box = ctk.CTkFrame(metrics_frame, fg_color="#222222", corner_radius=10)
count_box.pack(side="left", fill="both", expand=True, padx=(0, 5))
ctk.CTkLabel(count_box, text="DEFECT COUNT", text_color="#888888").pack(pady=(8, 0))
defect_var = ctk.StringVar(value="0")
ctk.CTkLabel(count_box, textvariable=defect_var, font=ctk.CTkFont(size=24, weight="bold")).pack(pady=(0, 8))

conc_box = ctk.CTkFrame(metrics_frame, fg_color="#222222", corner_radius=10)
conc_box.pack(side="right", fill="both", expand=True, padx=(5, 0))
ctk.CTkLabel(conc_box, text="CONCENTRATED", text_color="#888888").pack(pady=(8, 0))
conc_var = ctk.StringVar(value="-")
ctk.CTkLabel(conc_box, textvariable=conc_var, font=ctk.CTkFont(size=24, weight="bold")).pack(pady=(0, 8))

ratio_box = ctk.CTkFrame(info_frame, fg_color="#222222", corner_radius=10)
ratio_box.pack(fill="x", pady=8)
ratio_header = ctk.CTkFrame(ratio_box, fg_color="transparent")
ratio_header.pack(fill="x", padx=12, pady=(8, 5))
ctk.CTkLabel(ratio_header, text="DEFECT RATIO", text_color="#888888").pack(side="left")
ratio_text_var = ctk.StringVar(value="0.0%")
ctk.CTkLabel(ratio_header, textvariable=ratio_text_var).pack(side="right")
ratio_bar = ctk.CTkProgressBar(ratio_box, height=12)
ratio_bar.pack(fill="x", padx=12, pady=(0, 12)); ratio_bar.set(0)

reason_box = ctk.CTkFrame(info_frame, fg_color="#222222", corner_radius=10)
reason_box.pack(fill="x", pady=5)
ctk.CTkLabel(reason_box, text="DIAGNOSTIC REASON", text_color="#888888").pack(anchor="w", padx=12, pady=(8, 0))
reason_var = ctk.StringVar(value="-")
ctk.CTkLabel(reason_box, textvariable=reason_var, justify="left", wraplength=370).pack(anchor="w", padx=12, pady=(5, 10))

footer_frame = ctk.CTkFrame(root, fg_color="#111111", corner_radius=0, height=35)
footer_frame.pack(fill="x", side="bottom")
footer_frame.pack_propagate(False)
status_indicator = ctk.CTkLabel(footer_frame, text="○ SYSTEM STANDBY", font=ctk.CTkFont(size=12, weight="bold"), text_color="#777777")
status_indicator.pack(side="left", padx=20, pady=5)

threading.Thread(target=rfid_listener, daemon=True).start()
root.mainloop()