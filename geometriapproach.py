"""
import os
import sys
import time
import urllib.request
import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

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

# Landmark Indeks
RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_IRIS_CENTER = 133, 33, 468
LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_IRIS_CENTER = 362, 263, 473

NOSE_TIP = 1
FACE_RIGHT = 234
FACE_LEFT = 454
FACE_TOP = 10
FACE_BOTTOM = 152

CLASSES = ['A', 'B', 'C', 'D', 'E']
previous_action_candidate = None

# =============================================================================
# 2. KALIBRASI 3 TITIK & AMBANG BATAS ASIMETRIS (LTR READING BIAS)
# =============================================================================
OFFSET_A = -8.0  # Kiri (A)
OFFSET_C = 0.0   # Tengah (C)
OFFSET_E = 8.0   # Kanan (E)

# BATAS REGION ASIMETRIS (Skala 0.0 s.d 1.0)
# Dibuat lebih responsif ke arah kanan (D & E) untuk mengompensasi kebiasaan LTR
THRESH_AB = 0.20  # Batas A -> B
THRESH_BC = 0.42  # Batas B -> C (Area C diperlebar sedikit)
THRESH_CD = 0.58  # Batas C -> D (Diturunkan dari 0.60 agar D cepat terpicu)
THRESH_DE = 0.74  # Batas D -> E (Diturunkan dari 0.80 agar E tidak butuh lirikan ekstrem)

YAW_MIN, YAW_MAX = 0.38, 0.62
PITCH_MIN, PITCH_MAX = 0.35, 0.58

def check_head_pose_straight(mesh):
    face_w = mesh[FACE_LEFT].x - mesh[FACE_RIGHT].x
    face_h = mesh[FACE_BOTTOM].y - mesh[FACE_TOP].y
    
    if face_w <= 0 or face_h <= 0:
        return False, 0.5, 0.5
        
    yaw_ratio = (mesh[NOSE_TIP].x - mesh[FACE_RIGHT].x) / face_w
    pitch_ratio = (mesh[NOSE_TIP].y - mesh[FACE_TOP].y) / face_h
    
    is_straight = (YAW_MIN <= yaw_ratio <= YAW_MAX) and (PITCH_MIN <= pitch_ratio <= PITCH_MAX)
    return is_straight, yaw_ratio, pitch_ratio

def normalize_piecewise(val, offset_a, offset_c, offset_e):
    if val < offset_c:
        if offset_c - offset_a == 0:
            return 0.25
        norm = 0.5 * (val - offset_a) / (offset_c - offset_a)
    else:
        if offset_e - offset_c == 0:
            return 0.75
        norm = 0.5 + 0.5 * (val - offset_c) / (offset_e - offset_c)
    return float(np.clip(norm, 0.0, 1.0))

# =============================================================================
# 3. HELPER RENDERING UI CANVAS
# =============================================================================
def draw_ui_canvas(canvas_w, canvas_h, active_label, candidate_label, is_straight):
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    
    block_w = canvas_w // 5
    margin = int(canvas_w * 0.015)
    y1 = int(canvas_h * 0.25)
    y2 = int(canvas_h * 0.75)
    
    for i, cls in enumerate(CLASSES):
        x1 = i * block_w + margin
        x2 = (i + 1) * block_w - margin
        
        if cls == active_label and is_straight:
            bg_color, border_color, text_color = (72, 199, 116), (38, 137, 72), (255, 255, 255)
        elif cls == active_label and not is_straight:
            bg_color, border_color, text_color = (180, 180, 180), (120, 120, 120), (255, 255, 255)
        else:
            bg_color, border_color, text_color = (240, 240, 240), (180, 180, 180), (80, 80, 80)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, 4)

        if cls == candidate_label:
            cv2.rectangle(canvas, (x1-5, y1-5), (x2+5, y2+5), (0, 215, 255), 6)

        scale = canvas_h / 250.0
        text_size = cv2.getTextSize(cls, cv2.FONT_HERSHEY_SIMPLEX, scale, 4)[0]
        text_x = x1 + (block_w - 2 * margin - text_size[0]) // 2
        text_y = y1 + ((y2 - y1) + text_size[1]) // 2
        cv2.putText(canvas, cls, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 5, cv2.LINE_AA)

    status_str = "STATUS: KEPALA LURUS (SISTEM AKTIF)" if is_straight else "STATUS: KEPALA MIRING (SISTEM DIKUNCI)"
    status_color = (38, 137, 72) if is_straight else (0, 0, 200)
    
    cv2.putText(canvas, status_str, (40, int(canvas_h * 0.1)),
                cv2.FONT_HERSHEY_SIMPLEX, scale * 0.35, status_color, 2)
    return canvas

# =============================================================================
# 4. WEBCAM STREAM & MAIN LOOP
# =============================================================================
SCREEN_W, SCREEN_H = pyautogui.size()

WINDOW_NAME = "Layar Opsi Jawaban (A-E)"
cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cap = cv2.VideoCapture(0)
print("[INFO] Membuka webcam... Tekan 'q' untuk keluar.")

start_time = time.time()
detected_label = 'C'
is_head_straight = True

while cap.isOpened():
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

        is_head_straight, yaw_r, pitch_r = check_head_pose_straight(mesh)

        p_r_inner = np.array([mesh[RIGHT_EYE_INNER].x * w, mesh[RIGHT_EYE_INNER].y * h])
        p_r_outer = np.array([mesh[RIGHT_EYE_OUTER].x * w, mesh[RIGHT_EYE_OUTER].y * h])
        p_r_iris  = np.array([mesh[RIGHT_IRIS_CENTER].x * w, mesh[RIGHT_IRIS_CENTER].y * h])

        p_l_inner = np.array([mesh[LEFT_EYE_INNER].x * w, mesh[LEFT_EYE_INNER].y * h])
        p_l_outer = np.array([mesh[LEFT_EYE_OUTER].x * w, mesh[LEFT_EYE_OUTER].y * h])
        p_l_iris  = np.array([mesh[LEFT_IRIS_CENTER].x * w, mesh[LEFT_IRIS_CENTER].y * h])

        eye_center_r = (p_r_inner + p_r_outer) / 2.0
        eye_center_l = (p_l_inner + p_l_outer) / 2.0

        offset_r_x = p_r_iris[0] - eye_center_r[0]
        offset_l_x = p_l_iris[0] - eye_center_l[0]
        avg_offset_x = (offset_r_x + offset_l_x) / 2.0

        # Hitung norm_offset di luar blok pengecekan agar selalu tersedia untuk telemetri
        norm_offset = normalize_piecewise(avg_offset_x, OFFSET_A, OFFSET_C, OFFSET_E)

        # HANYA PERBARUI STATUS OPSI JIKA KEPALA LURUS
        if is_head_straight:
            if norm_offset <= THRESH_AB:
                detected_label = 'A'
            elif THRESH_AB < norm_offset <= THRESH_BC:
                detected_label = 'B'
            elif THRESH_BC < norm_offset <= THRESH_CD:
                detected_label = 'C'
            elif THRESH_CD < norm_offset <= THRESH_DE:
                detected_label = 'D'
            else:
                detected_label = 'E'

            # Debounce Action Trigger
            if detected_label in ['A', 'B', 'D', 'E']:
                previous_action_candidate = detected_label
            elif detected_label == 'C' and previous_action_candidate is not None:
                print(f"[ACTION TRIGGERED] Pilihan Terpilih: Opsi {previous_action_candidate}")
                pyautogui.press(previous_action_candidate.lower())
                previous_action_candidate = None

        # Telemetri (aman dipanggil kapan saja)
        pose_color = (0, 255, 0) if is_head_straight else (0, 0, 255)
        cv2.putText(frame, f"Pose Straight: {is_head_straight} (Yaw:{yaw_r:.2f}, Pitch:{pitch_r:.2f})", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pose_color, 2)
        cv2.putText(frame, f"Offset X: {avg_offset_x:+.2f}px | Norm: {norm_offset:.2f} | Gaze: {detected_label}", 
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    ui_canvas = draw_ui_canvas(SCREEN_W, SCREEN_H, detected_label, previous_action_candidate, is_head_straight)

    cv2.imshow("Webcam Tracking", frame)
    cv2.imshow(WINDOW_NAME, ui_canvas)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a') and 'avg_offset_x' in locals():
        OFFSET_A = avg_offset_x
        print(f"[CALIB] Batas A (Kiri): {OFFSET_A:.2f} px")
    elif key == ord('c') and 'avg_offset_x' in locals():
        OFFSET_C = avg_offset_x
        print(f"[CALIB] Batas C (Tengah): {OFFSET_C:.2f} px")
    elif key == ord('e') and 'avg_offset_x' in locals():
        OFFSET_E = avg_offset_x
        print(f"[CALIB] Batas E (Kanan): {OFFSET_E:.2f} px")

cap.release()
cv2.destroyAllWindows()
"""

"""
import os
import sys
import time
import urllib.request
import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Nonaktifkan delay bawaan PyAutoGUI agar gerakan kursor real-time
pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = False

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

# Landmark Indeks Mata & Iris
RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_IRIS_CENTER = 133, 33, 468
LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_IRIS_CENTER = 362, 263, 473

# Landmark Kelopak Mata untuk EAR (Blink Detection)
RIGHT_EYE_EAR_PTS = [159, 145, 133, 33]
LEFT_EYE_EAR_PTS  = [386, 374, 362, 263]

NOSE_TIP, FACE_RIGHT, FACE_LEFT, FACE_TOP, FACE_BOTTOM = 1, 234, 454, 10, 152

# =============================================================================
# 2. RESOLUSI LAYAR, SMOOTHING (EMA), DAN PARAMETER KALIBRASI 2D
# =============================================================================
SCREEN_W, SCREEN_H = pyautogui.size()

# Rentang Offset Pupil Sumbu X dan Y (Bisa Dikalibrasi via Keyboard)
OFFSET_MIN_X = -6.0  # Lirik Paling Kiri
OFFSET_MAX_X =  6.0  # Lirik Paling Kanan
OFFSET_MIN_Y = -3.0  # Lirik Paling Atas
OFFSET_MAX_Y =  3.0  # Lirik Paling Bawah

# Parameter Exponential Moving Average (EMA) untuk Mengurangi Jitter Kursor
ALPHA = 0.25  # Semakin kecil (misal 0.15) semakin mulus/halus, semakin besar (misal 0.4) semakin cepat
smooth_x, smooth_y = SCREEN_W / 2.0, SCREEN_H / 2.0

# Ambang Batas Kedipan Mata untuk Klik
EAR_THRESHOLD = 0.18
BLINK_MIN_TIME = 1.0
BLINK_MAX_TIME = 2.5

YAW_MIN, YAW_MAX = 0.38, 0.62
PITCH_asdwMIN, PITCH_MAX = 0.35, 0.58

def calculate_ear(mesh, eye_pts, w, h):
    top = np.array([mesh[eye_pts[0]].x * w, mesh[eye_pts[0]].y * h])
    bottom = np.array([mesh[eye_pts[1]].x * w, mesh[eye_pts[1]].y * h])
    inner = np.array([mesh[eye_pts[2]].x * w, mesh[eye_pts[2]].y * h])
    outer = np.array([mesh[eye_pts[3]].x * w, mesh[eye_pts[3]].y * h])
    
    vert_dist = np.linalg.norm(top - bottom)
    horiz_dist = np.linalg.norm(inner - outer)
    return (vert_dist / horiz_dist) if horiz_dist != 0 else 0.3

def check_head_pose_straight(mesh):
    face_w = mesh[FACE_LEFT].x - mesh[FACE_RIGHT].x
    face_h = mesh[FACE_BOTTOM].y - mesh[FACE_TOP].y
    if face_w <= 0 or face_h <= 0: return False, 0.5, 0.5
    yaw_ratio = (mesh[NOSE_TIP].x - mesh[FACE_RIGHT].x) / face_w
    pitch_ratio = (mesh[NOSE_TIP].y - mesh[FACE_TOP].y) / face_h
    return (YAW_MIN <= yaw_ratio <= YAW_MAX) and (PITCH_MIN <= pitch_ratio <= PITCH_MAX), yaw_ratio, pitch_ratio

# =============================================================================
# 3. WEBCAM STREAM & CONTINUOUS GAZE MAPPING LOOP
# =============================================================================
cap = cv2.VideoCapture(0)
print("[INFO] 2D Continuous Direct Gaze Tracker Aktif!")
print("[PANDUAN KALIBRASI 4 ARAH]:")
print("  - Lirik Paling KIRI  -> Tekan 'a'")
print("  - Lirik Paling KANAN -> Tekan 'd'")
print("  - Lirik Paling ATAS  -> Tekan 'w'")
print("  - Lirik Paling BAWAH -> Tekan 's'")
print("  - Kedip 1-2 detik    -> KLIK KURSOR MOUSE")

start_time = time.time()
blink_start_time = None

while cap.isOpened():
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
        is_head_straight, yaw_r, pitch_r = check_head_pose_straight(mesh)

        # A. Ambil Koordinat Landmark Mata & Iris (Sumbu X dan Y)
        p_r_inner = np.array([mesh[RIGHT_EYE_INNER].x * w, mesh[RIGHT_EYE_INNER].y * h])
        p_r_outer = np.array([mesh[RIGHT_EYE_OUTER].x * w, mesh[RIGHT_EYE_OUTER].y * h])
        p_r_iris  = np.array([mesh[RIGHT_IRIS_CENTER].x * w, mesh[RIGHT_IRIS_CENTER].y * h])

        p_l_inner = np.array([mesh[LEFT_EYE_INNER].x * w, mesh[LEFT_EYE_INNER].y * h])
        p_l_outer = np.array([mesh[LEFT_EYE_OUTER].x * w, mesh[LEFT_EYE_OUTER].y * h])
        p_l_iris  = np.array([mesh[LEFT_IRIS_CENTER].x * w, mesh[LEFT_IRIS_CENTER].y * h])

        # B. Hitung Midpoint (Pusat Mata) X dan Y
        eye_center_r = (p_r_inner + p_r_outer) / 2.0
        eye_center_l = (p_l_inner + p_l_outer) / 2.0

        # C. LOGIKA FATEMI: Offset 2D (Pupil - Center) Sumbu X dan Y
        offset_r_x = p_r_iris[0] - eye_center_r[0]
        offset_r_y = p_r_iris[1] - eye_center_r[1]
        
        offset_l_x = p_l_iris[0] - eye_center_l[0]
        offset_l_y = p_l_iris[1] - eye_center_l[1]

        avg_offset_x = (offset_r_x + offset_l_x) / 2.0
        avg_offset_y = (offset_r_y + offset_l_y) / 2.0

        # D. Hitung EAR Kedipan Mata
        ear_r = calculate_ear(mesh, RIGHT_EYE_EAR_PTS, w, h)
        ear_l = calculate_ear(mesh, LEFT_EYE_EAR_PTS, w, h)
        avg_ear = (ear_r + ear_l) / 2.0
        is_blinking = avg_ear < EAR_THRESHOLD

        if is_head_straight:
            # E. INTERPOLASI LINIER 2D (FATEMI METHOD): Map Offset Pupil ke Piksel Layar
            target_screen_x = np.interp(avg_offset_x, [OFFSET_MIN_X, OFFSET_MAX_X], [0, SCREEN_W])
            target_screen_y = np.interp(avg_offset_y, [OFFSET_MIN_Y, OFFSET_MAX_Y], [0, SCREEN_H])

            # F. LOW-PASS FILTER / SMOOTHING: Mencegah Kursor Bergetar (Jitter)
            if not is_blinking:
                smooth_x = ALPHA * target_screen_x + (1.0 - ALPHA) * smooth_x
                smooth_y = ALPHA * target_screen_y + (1.0 - ALPHA) * smooth_y

                # Gerakkan Kursor Mouse Fisik ke Koordinat Hasil Pandangan Mata
                pyautogui.moveTo(int(smooth_x), int(smooth_y), _pause=False)

            # G. BLINK-TO-CLICK TRIGGER (Kedip 1 - 2.5 Detik)
            if is_blinking:
                if blink_start_time is None:
                    blink_start_time = time.time()
                
                duration = time.time() - blink_start_time
                cv2.putText(frame, f"HOLD BLINK: {duration:.1f}s", (20, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
            else:
                if blink_start_time is not None:
                    duration = time.time() - blink_start_time
                    if BLINK_MIN_TIME <= duration <= BLINK_MAX_TIME:
                        print(f"[CLICK!] Melakukan Klik di Koordinat Layar: ({int(smooth_x)}, {int(smooth_y)})")
                        pyautogui.click(int(smooth_x), int(smooth_y))
                    blink_start_time = None

        # Telemetri Kamera
        color = (0, 255, 0) if is_head_straight else (0, 0, 255)
        cv2.putText(frame, f"Mouse POS: ({int(smooth_x)}, {int(smooth_y)})", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"Offset 2D: X={avg_offset_x:+.2f} | Y={avg_offset_y:+.2f}", 
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("2D Direct Gaze Controller", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): 
        break
    elif key == ord('a') and 'avg_offset_x' in locals():
        OFFSET_MIN_X = avg_offset_x
        print(f"[CALIB] Batas KIRI (X Min) diset: {OFFSET_MIN_X:.2f} px")
    elif key == ord('d') and 'avg_offset_x' in locals():
        OFFSET_MAX_X = avg_offset_x
        print(f"[CALIB] Batas KANAN (X Max) diset: {OFFSET_MAX_X:.2f} px")
    elif key == ord('w') and 'avg_offset_y' in locals():
        OFFSET_MIN_Y = avg_offset_y
        print(f"[CALIB] Batas ATAS (Y Min) diset: {OFFSET_MIN_Y:.2f} px")
    elif key == ord('s') and 'avg_offset_y' in locals():
        OFFSET_MAX_Y = avg_offset_y
        print(f"[CALIB] Batas BAWAH (Y Max) diset: {OFFSET_MAX_Y:.2f} px")

cap.release()
cv2.destroyAllWindows()
"""


import os
import sys
import time
import urllib.request
import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = False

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

# Landmark Indeks
RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_IRIS_CENTER = 133, 33, 468
LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_IRIS_CENTER = 362, 263, 473
RIGHT_EYE_EAR_PTS = [159, 145, 133, 33]
LEFT_EYE_EAR_PTS  = [386, 374, 362, 263]
NOSE_TIP, FACE_RIGHT, FACE_LEFT, FACE_TOP, FACE_BOTTOM = 1, 234, 454, 10, 152

# =============================================================================
# 2. RESOLUSI LAYAR & KOORDINAT TARGET SNAPPING (STICKY VIEWPORT Y = 75%)
# =============================================================================
SCREEN_W, SCREEN_H = pyautogui.size()

TARGET_Y = int(SCREEN_H * 0.75)
TARGET_COORDS = {
    'A': (int(SCREEN_W * 0.10), TARGET_Y),
    'B': (int(SCREEN_W * 0.30), TARGET_Y),
    'C': (int(SCREEN_W * 0.50), TARGET_Y),
    'D': (int(SCREEN_W * 0.70), TARGET_Y),
    'E': (int(SCREEN_W * 0.90), TARGET_Y)
}

OFFSET_A, OFFSET_C, OFFSET_E = -8.0, 0.0, 8.0

# Threshold Asimetris LTR
THRESH_AB, THRESH_BC, THRESH_CD, THRESH_DE = 0.20, 0.42, 0.58, 0.74

# Parameter EAR Kedipan
EAR_THRESHOLD = 0.18
BLINK_MIN_TIME = 1.0
BLINK_MAX_TIME = 2.5

# Pose & Gesture Scroll Threshold
YAW_MIN, YAW_MAX = 0.38, 0.62
PITCH_MIN, PITCH_MAX = 0.35, 0.58

PITCH_SCROLL_UP = 0.33     # Menengadah sedikit saja
PITCH_SCROLL_DOWN = 0.60   # Menunduk sedikit saja

# Kecepatan & Step Scroll Halus
SCROLL_STEP = 50           # Nilai piksel scroll bertahap (kecil = halus)
SCROLL_INTERVAL = 0.05     # Delay antarlangkah (0.05s untuk pergerakan mulus)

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
    if face_w <= 0 or face_h <= 0: return False, 0.5, 0.5
    
    yaw_ratio = (mesh[NOSE_TIP].x - mesh[FACE_RIGHT].x) / face_w
    pitch_ratio = (mesh[NOSE_TIP].y - mesh[FACE_TOP].y) / face_h
    
    is_straight = (YAW_MIN <= yaw_ratio <= YAW_MAX) and (PITCH_MIN <= pitch_ratio <= PITCH_MAX)
    return is_straight, yaw_ratio, pitch_ratio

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
print("[INFO] System Active: Snapping + Head Pitch Scroll Gesture.")

start_time = time.time()
blink_start_time = None
last_scroll_time = 0
current_locked_label = 'C'

while cap.isOpened():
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
        is_head_straight, yaw_r, pitch_r = check_head_pose(mesh)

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

        # 1. GESTURE SMOOTH SCROLL (Pelan & Halus)
        if pitch_r < PITCH_SCROLL_UP and (current_time - last_scroll_time > SCROLL_INTERVAL):
            pyautogui.scroll(SCROLL_STEP) # Scroll up pelan
            last_scroll_time = current_time
            cv2.putText(frame, "SCROLL: UP (SMOOTH)", (20, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        elif pitch_r > PITCH_SCROLL_DOWN and (current_time - last_scroll_time > SCROLL_INTERVAL):
            pyautogui.scroll(-SCROLL_STEP) # Scroll down pelan
            last_scroll_time = current_time
            cv2.putText(frame, "SCROLL: DOWN (SMOOTH)", (20, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        # 2. GAZE SNAPPING & BLINK CLICK (Aktif saat posisi kepala kembali lurus)
        elif is_head_straight:
            if norm_offset <= THRESH_AB: detected_label = 'A'
            elif norm_offset <= THRESH_BC: detected_label = 'B'
            elif norm_offset <= THRESH_CD: detected_label = 'C'
            elif norm_offset <= THRESH_DE: detected_label = 'D'
            else: detected_label = 'E'

            # Snap Kursor ke Kartu Jawaban
            if detected_label != current_locked_label and not is_blinking:
                current_locked_label = detected_label
                target_x, target_y = TARGET_COORDS[current_locked_label]
                pyautogui.moveTo(target_x, target_y)

            # Eksekusi Klik via Kedipan Mata (1.0 - 2.5s)
            if is_blinking:
                if blink_start_time is None:
                    blink_start_time = time.time()
                duration = time.time() - blink_start_time
                cv2.putText(frame, f"HOLD BLINK: {duration:.1f}s", (20, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
            else:
                if blink_start_time is not None:
                    duration = time.time() - blink_start_time
                    if BLINK_MIN_TIME <= duration <= BLINK_MAX_TIME:
                        click_x, click_y = TARGET_COORDS[current_locked_label]
                        print(f"[KLIK EKSEKUSI] Opsi {current_locked_label} dipilih pada ({click_x}, {click_y})")
                        pyautogui.click(click_x, click_y)
                    blink_start_time = None

        # Telemetri
        status_color = (0, 255, 0) if is_head_straight else (0, 0, 255)
        cv2.putText(frame, f"Locked: {current_locked_label} | Pitch: {pitch_r:.2f}", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(frame, f"Offset X: {avg_offset_x:+.2f}px | EAR: {avg_ear:.2f}", 
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imshow("Gaze Snapping & Scroll Controller", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    elif key == ord('a') and 'avg_offset_x' in locals(): OFFSET_A = avg_offset_x
    elif key == ord('c') and 'avg_offset_x' in locals(): OFFSET_C = avg_offset_x
    elif key == ord('e') and 'avg_offset_x' in locals(): OFFSET_E = avg_offset_x

cap.release()
cv2.destroyAllWindows()