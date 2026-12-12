import os
import sys
import time
import random
import csv
import urllib.request
import cv2
import numpy as np
import pyautogui
import mediapipe as mp
import keyboard
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = False

# =============================================================================
# 0. KONFIGURASI AUTOMATED TESTING MODE
# =============================================================================
TESTING_MODE = True       # Set True untuk mode pengujian otomatis, False untuk penggunaan normal
SAMPLES_PER_OPTION = 25   # 20 kali per opsi (Total 100 kali pengujian)

if TESTING_MODE:
    raw_targets = ['A', 'B', 'C', 'D', 'E'] * SAMPLES_PER_OPTION
    random.shuffle(raw_targets)  # Mengacak urutan target agar tidak bias
    target_queue = raw_targets
    current_test_idx = 0
    total_tests = len(target_queue)
    test_logs = []  # Menyimpan pair (Ground Truth, Predicted)

def export_confusion_matrix(logs):
    """Menghitung Confusion Matrix, menampilkan tabel Markdown, dan menyimpan ke CSV."""
    if not logs:
        print("[INFO] Tidak ada data pengujian yang tercatat.")
        return

    options = ['A', 'B', 'C', 'D', 'E']
    matrix = {actual: {pred: 0 for pred in options} for actual in options}
    
    for actual, pred in logs:
        if actual in options and pred in options:
            matrix[actual][pred] += 1
            
    print("\n" + "="*70)
    print("HASIL EVALUASI AKURASI GAZE TRACKING (CONFUSION MATRIX)")
    print("="*70)
    
    # Cetak Format Tabel Markdown untuk Skripsi / Laporan
    header = "| Target Opsi | " + " | ".join([f"Terdeteksi {o}" for o in options]) + " | Total Uji | Akurasi (%) |"
    divider = "| " + " | ".join([":---:"] * (len(options) + 3)) + " |"
    print(header)
    print(divider)
    
    total_correct = 0
    total_samples = len(logs)
    
    for actual in options:
        actual_total = sum(matrix[actual].values())
        correct = matrix[actual][actual]
        total_correct += correct
        acc = (correct / actual_total * 100) if actual_total > 0 else 0.0
        
        counts = [str(matrix[actual][pred]) for pred in options]
        row_str = f"| **{actual}** | " + " | ".join(counts) + f" | {actual_total} | {acc:.1f}% |"
        print(row_str)
        
    overall_acc = (total_correct / total_samples * 100) if total_samples > 0 else 0.0
    print(f"| **Overall** | - | - | - | - | - | **{total_samples}** | **{overall_acc:.2f}%** |")
    print("="*70 + "\n")
    
    # =========================================================================
    # LOGIKA AUTO-INCREMENT NAMA FILE CSV (1), (2), DST.
    # =========================================================================
    base_name = "hasil_pengujian_gaze"
    extension = ".csv"
    csv_filename = f"{base_name}{extension}"
    counter = 1

    while os.path.exists(csv_filename):
        csv_filename = f"{base_name} ({counter}){extension}"
        counter += 1

    with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['No', 'Ground_Truth', 'Predicted', 'Status'])
        for idx, (gt, pred) in enumerate(logs, 1):
            status = 'SUCCESS' if gt == pred else 'MISCLASSIFIED'
            writer.writerow([idx, gt, pred, status])
            
    print(f"[INFO] Data mentah pengujian berhasil disimpan ke file '{csv_filename}'\n")

# =============================================================================
# 1. INISIALISASI MEDIAPIPE TASKS
# =============================================================================
MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("[INFO] Mengunduh model resmi MediaPipe Face Landmarker...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    running_mode=vision.RunningMode.VIDEO
)
landmarker = vision.FaceLandmarker.create_from_options(options)

# Landmark Indeks Mata & Wajah
RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_IRIS_CENTER = 133, 33, 468
LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_IRIS_CENTER = 362, 263, 473
RIGHT_EYE_EAR_PTS = [159, 145, 133, 33]
LEFT_EYE_EAR_PTS  = [386, 374, 362, 263]
NOSE_TIP, FACE_RIGHT, FACE_LEFT, FACE_TOP, FACE_BOTTOM = 1, 234, 454, 10, 152

# =============================================================================
# 2. CONFIGURATION & THRESHOLDS
# =============================================================================
SCREEN_W, SCREEN_H = pyautogui.size()
TARGET_Y = int(SCREEN_H * 0.86)

SHOW_GUI = True

TARGET_COORDS = {
    'A': (int(SCREEN_W * 0.10), TARGET_Y),
    'B': (int(SCREEN_W * 0.30), TARGET_Y),
    'C': (int(SCREEN_W * 0.50), TARGET_Y),
    'D': (int(SCREEN_W * 0.70), TARGET_Y),
    'E': (int(SCREEN_W * 0.90), TARGET_Y)
}

# Parameter Kalibrasi Horizontal (Pupil Offset)
OFFSET_A, OFFSET_C, OFFSET_E = -8.0, 0.0, 8.0
THRESH_AB, THRESH_BC, THRESH_CD, THRESH_DE = 0.20, 0.42, 0.56, 0.78

# EAR Thresholds (Kedipan Mata)
EAR_THRESHOLD = 0.18
BLINK_OPTION_MIN, BLINK_OPTION_MAX = 1.0, 2.5
BLINK_SUBMIT_MIN, BLINK_SUBMIT_MAX = 3.2, 5.0

# Head Pose & Scroll Gesture Thresholds
YAW_MIN, YAW_MAX = 0.38, 0.62
PITCH_MIN, PITCH_MAX = 0.35, 0.58
PITCH_SCROLL_UP = 0.33
PITCH_SCROLL_DOWN = 0.60
SCROLL_STEP = 50
SCROLL_INTERVAL = 0.05

# Head Roll Tilt Thresholds (Miring Kiri / Kanan)
ROLL_LEFT_THRESH = 40.0   # Miring Kiri  -> Previous Page (F8)
ROLL_RIGHT_THRESH = -40.0 # Miring Kanan -> Next Page (F9)
GESTURE_COOLDOWN = 1.2    # Cooldown agar tidak terdorong ganda

# =============================================================================
# KONFIGURASI JENDELA WEBCAM (ALWAYS ON TOP & RESIZABLE)
# =============================================================================
WINDOW_NAME = "Gaze & Gestural Exam Controller"

if SHOW_GUI:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_FREERATIO)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    cv2.resizeWindow(WINDOW_NAME, int(SCREEN_W / 2), SCREEN_H)
    cv2.moveWindow(WINDOW_NAME, int(SCREEN_W / 2), 0)

def calculate_ear(mesh, eye_pts, w, h):
    top = np.array([mesh[eye_pts[0]].x * w, mesh[eye_pts[0]].y * h])
    bottom = np.array([mesh[eye_pts[1]].x * w, mesh[eye_pts[1]].y * h])
    inner = np.array([mesh[eye_pts[2]].x * w, mesh[eye_pts[2]].y * h])
    outer = np.array([mesh[eye_pts[3]].x * w, mesh[eye_pts[3]].y * h])
    
    vert_dist = np.linalg.norm(top - bottom)
    horiz_dist = np.linalg.norm(inner - outer)
    return (vert_dist / horiz_dist) if horiz_dist != 0 else 0.3

def check_head_pose(mesh):
    face_w = mesh[FACE_LEFT].x - mesh[FACE_RIGHT].x
    face_h = mesh[FACE_BOTTOM].y - mesh[FACE_TOP].y
    if face_w <= 0 or face_h <= 0: return False, 0.5, 0.5, 0.0
    
    yaw_ratio = (mesh[NOSE_TIP].x - mesh[FACE_RIGHT].x) / face_w
    pitch_ratio = (mesh[NOSE_TIP].y - mesh[FACE_TOP].y) / face_h
    
    dy = mesh[LEFT_EYE_INNER].y - mesh[RIGHT_EYE_INNER].y
    dx = mesh[LEFT_EYE_INNER].x - mesh[RIGHT_EYE_INNER].x
    roll_angle = np.degrees(np.arctan2(dy, dx))
    
    is_straight = (YAW_MIN <= yaw_ratio <= YAW_MAX) and (PITCH_MIN <= pitch_ratio <= PITCH_MAX) and (abs(roll_angle) < 10.0)
    return is_straight, yaw_ratio, pitch_ratio, roll_angle

def normalize_piecewise(val, offset_a, offset_c, offset_e):
    if val < offset_c:
        if offset_c - offset_a == 0: return 0.25
        norm = 0.5 * (val - offset_a) / (offset_c - offset_a)
    else:
        if offset_e - offset_c == 0: return 0.75
        norm = 0.5 + 0.5 * (val - offset_c) / (offset_e - offset_c)
    return float(np.clip(norm, 0.0, 1.0))

# =============================================================================
# 3. MAIN LOOP TRACKER
# =============================================================================
cap = cv2.VideoCapture(0)
print("[INFO] System Active: Gaze Snapping + Gesture Navigation")
print("[PANDUAN KEDIP / GESTURE]:")
print("  - Menatap A-E           : Kursor Snap ke Kartu Jawaban")
print("  - Kedip 1.0 - 2.5 Detik : Pilih Opsi Jawaban")
print("  - Kedip 3.2 - 5.0 Detik : Confirm / Submit (F10 - Tekan 3x bertahap)")
print("  - Menengadah / Menunduk : Scroll Mulus Up / Down")
print("  - Miring Kepala Kiri    : Halaman Sebelumnya (F8)")
print("  - Miring Kepala Kanan   : Halaman Selanjutnya (F9)")

if TESTING_MODE:
    print(f"\n[MODE PENGUJIANKU] Total {total_tests} sampel pengujian acak diaktifkan.")
    print("Ikuti petunjuk 'TARGET TATAP' pada layar kamera lalu lakukan KEDIP PILIH (1.0 - 2.5s).\n")

start_time = time.time()
blink_start_time = None
blink_target_label = None  # Menyimpan opsi yang dikunci di milidetik awal kedip
last_scroll_time = 0
last_nav_gesture_time = 0
current_locked_label = 'C'

while cap.isOpened():
    if keyboard.is_pressed('ctrl+shift+q'):
        print("[INFO] Skrip dihentikan lewat kombinasi tombol.")
        break
        
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    frame_timestamp_ms = int((time.time() - start_time) * 1000)
    
    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

    if result.face_landmarks:
        mesh = result.face_landmarks[0]
        is_head_straight, yaw_r, pitch_r, roll_deg = check_head_pose(mesh)

        p_r_inner = np.array([mesh[RIGHT_EYE_INNER].x * w, mesh[RIGHT_EYE_INNER].y * h])
        p_r_outer = np.array([mesh[RIGHT_EYE_OUTER].x * w, mesh[RIGHT_EYE_OUTER].y * h])
        p_r_iris  = np.array([mesh[RIGHT_IRIS_CENTER].x * w, mesh[RIGHT_IRIS_CENTER].y * h])

        p_l_inner = np.array([mesh[LEFT_EYE_INNER].x * w, mesh[LEFT_EYE_INNER].y * h])
        p_l_outer = np.array([mesh[LEFT_EYE_OUTER].x * w, mesh[LEFT_EYE_OUTER].y * h])
        p_l_iris  = np.array([mesh[LEFT_IRIS_CENTER].x * w, mesh[LEFT_IRIS_CENTER].y * h])

        avg_offset_x = ((p_r_iris[0] - (p_r_inner[0] + p_r_outer[0])/2.0) + 
                        (p_l_iris[0] - (p_l_inner[0] + p_l_outer[0])/2.0)) / 2.0
        norm_offset = normalize_piecewise(avg_offset_x, OFFSET_A, OFFSET_C, OFFSET_E)

        avg_ear = (calculate_ear(mesh, RIGHT_EYE_EAR_PTS, w, h) + calculate_ear(mesh, LEFT_EYE_EAR_PTS, w, h)) / 2.0
        is_blinking = avg_ear < EAR_THRESHOLD

        current_time = time.time()

        # A. GESTURE NAVIGASI PREV / NEXT (Miring Kepala Kiri / Kanan - ADJUSTED)
        if roll_deg < ROLL_RIGHT_THRESH and (current_time - last_nav_gesture_time > GESTURE_COOLDOWN):
            pyautogui.press('f8')
            last_nav_gesture_time = current_time
            cv2.putText(frame, "ACTION: PREVIOUS PAGE (F8)", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)

        elif roll_deg > ROLL_LEFT_THRESH and (current_time - last_nav_gesture_time > GESTURE_COOLDOWN):
            pyautogui.press('f9')
            last_nav_gesture_time = current_time
            cv2.putText(frame, "ACTION: NEXT PAGE (F9)", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # B. GESTURE SMOOTH SCROLL (Menengadah / Menunduk)
        elif pitch_r < PITCH_SCROLL_UP and (current_time - last_scroll_time > SCROLL_INTERVAL):
            pyautogui.scroll(SCROLL_STEP)
            last_scroll_time = current_time
            cv2.putText(frame, "SCROLL: UP", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        elif pitch_r > PITCH_SCROLL_DOWN and (current_time - last_scroll_time > SCROLL_INTERVAL):
            pyautogui.scroll(-SCROLL_STEP)
            last_scroll_time = current_time
            cv2.putText(frame, "SCROLL: DOWN", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        # C. GAZE SNAPPING & BLINK EXECUTION (Saat Kepala Tegak Lurus)
        elif is_head_straight:
            if norm_offset <= THRESH_AB: detected_label = 'A'
            elif norm_offset <= THRESH_BC: detected_label = 'B'
            elif norm_offset <= THRESH_CD: detected_label = 'C'
            elif norm_offset <= THRESH_DE: detected_label = 'D'
            else: detected_label = 'E'

            # Snap Kursor ke Tengah Kartu Jawaban (Hanya saat mata terbuka)
            if detected_label != current_locked_label and not is_blinking:
                current_locked_label = detected_label
                target_x, target_y = TARGET_COORDS[current_locked_label]
                pyautogui.moveTo(target_x, target_y)

            # LOGIKA PENANGANAN KEDIPAN MATA (LOCK-ON-BLINK-START)
            if is_blinking:
                if blink_start_time is None:
                    blink_start_time = time.time()
                    blink_target_label = current_locked_label  # Kunci opsi tepat saat mata mulai terpejam
                
                duration = time.time() - blink_start_time
                
                if duration >= BLINK_SUBMIT_MIN:
                    cv2.putText(frame, f"HOLD BLINK (SUBMIT / CONFIRM): {duration:.1f}s", (20, 90), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, f"LOCKED [{blink_target_label}] - HOLD BLINK: {duration:.1f}s", (20, 90), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
            else:
                if blink_start_time is not None:
                    duration = time.time() - blink_start_time
                    
                    # 1. Kedip Pilih Opsi (1.0 - 2.5 Detik)
                    if BLINK_OPTION_MIN <= duration <= BLINK_OPTION_MAX and blink_target_label:
                        click_x, click_y = TARGET_COORDS[blink_target_label]
                        print(f"[KLIK OPSI] Opsi {blink_target_label} dipilih pada ({click_x}, {click_y})")
                        pyautogui.click(click_x, click_y)
                        
                        # LOGGING OTOMATIS SAAT MODE PENGUJIANKU
                        if TESTING_MODE and current_test_idx < total_tests:
                            ground_truth = target_queue[current_test_idx]
                            predicted = blink_target_label  # Evaluasi berdasarkan opsi ter kunci
                            test_logs.append((ground_truth, predicted))
                            
                            status_str = "SUCCESS" if ground_truth == predicted else "MISCLASSIFIED"
                            print(f"[TEST LOG {current_test_idx+1}/{total_tests}] Target: {ground_truth} | Prediksi: {predicted} -> {status_str}")
                            
                            current_test_idx += 1
                            if current_test_idx >= total_tests:
                                print("\n[INFO] Pengujian 100 sampel selesai! Menghitung matriks akurasi...")
                                export_confusion_matrix(test_logs)
                                TESTING_MODE = False
                    
                    # 2. Kedip Super Long Submit / Confirm (3.2 - 5.0 Detik)
                    elif BLINK_SUBMIT_MIN <= duration <= BLINK_SUBMIT_MAX:
                        print(f"[ACTION CONFIRM / SUBMIT] Mengirimkan Sinyal F10")
                        pyautogui.press('f10')
                        
                    blink_start_time = None
                    blink_target_label = None

        # Telemetri & Prompt UI Kamera
        status_color = (0, 255, 0) if is_head_straight else (0, 0, 255)
        cv2.putText(frame, f"Locked: {current_locked_label} | Roll: {roll_deg:+.1f} deg", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(frame, f"Offset X: {avg_offset_x:+.2f}px | EAR: {avg_ear:.2f}", 
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Tampilkan Perintah Target Tatap Jika Mode Pengujian Aktif
        if TESTING_MODE and current_test_idx < total_tests:
            cv2.putText(frame, f"TARGET TATAP: [{target_queue[current_test_idx]}] ({current_test_idx+1}/{total_tests})", 
                        (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)

    if SHOW_GUI:
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a') and 'avg_offset_x' in locals():
            OFFSET_A = avg_offset_x
            print(f"[CALIB] Offset Kiri (A) diset: {OFFSET_A:.2f}")
        elif key == ord('c') and 'avg_offset_x' in locals():
            OFFSET_C = avg_offset_x
            print(f"[CALIB] Offset Tengah (C) diset: {OFFSET_C:.2f}")
        elif key == ord('e') and 'avg_offset_x' in locals():
            OFFSET_E = avg_offset_x
            print(f"[CALIB] Offset Kanan (E) diset: {OFFSET_E:.2f}")
    else:
        time.sleep(0.01)

cap.release()
cv2.destroyAllWindows()

# Jika program dihentikan sebelum 100 sampel selesai, tetap cetak data yang sudah terkumpul
if 'test_logs' in locals() and test_logs and TESTING_MODE:
    print("\n[INFO] Pengujian dihentikan sebelum selesai. Mengkalkulasi data yang ada...")
    export_confusion_matrix(test_logs)