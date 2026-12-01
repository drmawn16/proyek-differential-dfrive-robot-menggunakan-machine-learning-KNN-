import numpy as np
import cv2
import mediapipe as mp
import threading
import time
import math
import serial 
import pickle 

MODEL_FILENAME = "knn_gesture.pkl" 

# Konfigurasi Peta
MAP_WIDTH, MAP_HEIGHT = 580, 380
PERSON_X = MAP_WIDTH // 2
PERSON_Y = 100
DIST_STOP = 80.0
DIST_WARN = 175.0

global_gesture = "UNKNOWN"
robot_sim_x = MAP_WIDTH // 2
robot_sim_y = MAP_HEIGHT - 50 
exit_signal = False
ROBOT_SPEED = 0.5 

SERIAL_PORT = 'COM5'  
BAUDRATE = 115200

LABEL_MAP = { 0: "MAJU_3_JARI", 1: "STOP_KEPAL" }


loaded_model = None
try:
    with open(MODEL_FILENAME, 'rb') as file:
        loaded_model = pickle.load(file)
    print(f"✅ Model {MODEL_FILENAME} dimuat.")
except: pass

def calculate_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def get_finger_state_robust(hand_landmarks, handedness_label):
    
    fingers = []
    lm = hand_landmarks.landmark
    wrist = lm[0] 
   
    if handedness_label == 'Right':
        
        if lm[4].x < (lm[3].x - 0.01): fingers.append(1)
        else: fingers.append(0)
    else:
        if lm[4].x > (lm[3].x + 0.01): fingers.append(1)
        else: fingers.append(0)

    
    tip_ids = [8, 12, 16, 20] 
    pip_ids = [6, 10, 14, 18] 

    for tip_id, pip_id in zip(tip_ids, pip_ids):
        dist_tip = calculate_distance(lm[tip_id], wrist)
        dist_pip = calculate_distance(lm[pip_id], wrist)
      
        if dist_tip > (dist_pip * 1.05): 
            fingers.append(1)
        else:
            fingers.append(0)
            
    return fingers

def predict_hybrid(hand_landmarks, handedness_results):
    if handedness_results:
        hand_label = handedness_results.multi_handedness[0].classification[0].label
    else:
        hand_label = "Right"

    real_fingers = get_finger_state_robust(hand_landmarks, hand_label)
    final_gesture = "TIDAK DIKENALI" 

   
    if real_fingers == [1, 1, 1, 0, 0]:
        final_gesture = "MAJU_3_JARI"
    elif real_fingers == [0, 0, 0, 0, 0] or real_fingers == [1, 0, 0, 0, 0]:
        final_gesture = "GESTUR TIDAK DIKENALI"
    else:
      
        if loaded_model:
            landmarks_list = []
            for landmark in hand_landmarks.landmark:
                landmarks_list.extend([landmark.x, landmark.y, landmark.z])
            features = np.array(landmarks_list, dtype=np.float32).reshape(1, -1)
            try:
                idx = loaded_model.predict(features)[0]
                model_pred = LABEL_MAP.get(idx, "UNKNOWN")
                
                if model_pred == "MAJU_3_JARI" and real_fingers[1]==1 and real_fingers[2]==1:
                    final_gesture = "MAJU_3_JARI"
                elif model_pred == "STOP_KEPAL":
                    final_gesture = "STOP_KEPAL"
                else:
                    final_gesture = "TIDAK_VALID"
            except: 
                final_gesture = "TIDAK_VALID"
        else:
            final_gesture = "TIDAK_VALID"

    return final_gesture

def camera_processing_thread():
    global global_gesture, exit_signal
    mp_hands = mp.solutions.hands
    
    # SETUP MEDIA PIPE
    hands = mp_hands.Hands(
        static_image_mode=False, 
        max_num_hands=1, 
        model_complexity=1,         
        min_detection_confidence=0.4, #agar deteksi lebih baik di jarak jauh
        min_tracking_confidence=0.4
    )
    mp_drawing = mp.solutions.drawing_utils
    
    cap = cv2.VideoCapture(0)
    
    
    # agar tangan di jarak 2 meter punya cukup piksel
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("📷 Kamera HD (1280x720) Berjalan...")

    while not exit_signal:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        current_gesture = "STOP" 
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            current_gesture = predict_hybrid(hand_landmarks, results)
        
        global_gesture = current_gesture if current_gesture != "TIDAK_VALID" else "TIDAK DIKENALI"
        
        # Tampilan UI
        cv2.rectangle(frame, (0,0), (350, 60), (0,0,0), -1)
        color = (0, 255, 0) if global_gesture == "MAJU_3_JARI" else (0, 0, 255)
        cv2.putText(frame, f"PERINTAH: {global_gesture}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Resize tampilan jendela agar tidak memenuhi layar laptop (karena resolusi kamera besar)
        display_frame = cv2.resize(frame, (800, 450))
        cv2.imshow("Kamera Gesture HD", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit_signal = True
            break
            
    cap.release()
    cv2.destroyWindow("Kamera Gesture HD")

def draw_robot_star(img, center, size, color):
    cx, cy = center
    points = []
    angle = -math.pi / 2 
    step = math.pi / 5 
    for i in range(10):
        r = size if i % 2 == 0 else size * 0.4
        x = cx + int(math.cos(angle) * r)
        y = cy + int(math.sin(angle) * r)
        points.append((x, y))
        angle += step
    pts = np.array(points, np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(img, [pts], color)
    cv2.polylines(img, [pts], True, (255, 255, 255), 1)

def draw_stickman_with_lines(img, x, y, is_active=False):
    color = (255, 255, 255) 
    if is_active: color = (0, 255, 255) 
    cv2.circle(img, (x, y - 20), 10, color, 2)
    cv2.line(img, (x, y - 10), (x, y + 30), color, 2)
    if is_active:
        cv2.line(img, (x, y), (x - 20, y + 10), color, 2) 
        cv2.line(img, (x, y), (x + 20, y - 20), color, 2)
    else:
        cv2.line(img, (x, y), (x - 20, y + 10), color, 2)
        cv2.line(img, (x, y), (x + 20, y + 10), color, 2)
    cv2.line(img, (x, y + 30), (x - 15, y + 60), color, 2)
    cv2.line(img, (x, y + 30), (x + 15, y + 60), color, 2)
    cv2.putText(img, "USER", (x-20, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def main_simulation_loop():
    global robot_sim_x, robot_sim_y, exit_signal
    print("🚀 Simulasi Dimulai: High Res Mode...")
    serial_conn = None
    try:
        serial_conn = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0.1)
        time.sleep(2)
        print(f"✅ Serial Terhubung: {SERIAL_PORT}")
    except Exception as e: 
        print(f"⚠️ Serial Gagal: {e}")

    while not exit_signal:
        frame_sim = np.zeros((MAP_HEIGHT, MAP_WIDTH, 3), dtype=np.uint8)
        
        dist_y = abs(robot_sim_y - PERSON_Y)
        dx = PERSON_X - robot_sim_x
        dy = PERSON_Y - robot_sim_y
        dist_euclidean = math.sqrt(dx**2 + dy**2)
        
        robot_color = (0, 255, 0)
        allow_move = True         
        status_msg = "AMAN"

        if dist_y < DIST_STOP:
            robot_color = (0, 0, 255)
            allow_move = False
            status_msg = "STOP"
        elif dist_y < DIST_WARN:
            robot_color = (0, 255, 255)
            allow_move = True
            status_msg = "DEKAT"

        is_moving = False
        if global_gesture == "MAJU_3_JARI" and allow_move:
            is_moving = True
            if dist_euclidean > 1.0:
                robot_sim_x += (dx / dist_euclidean) * ROBOT_SPEED
                robot_sim_y += (dy / dist_euclidean) * ROBOT_SPEED
            if serial_conn:
                try: serial_conn.write("VEL,0.50,0.00\n".encode())
                except: pass
        else:
            is_moving = False
            if serial_conn:
                try: serial_conn.write("VEL,0.00,0.00\n".encode())
                except: pass

        draw_stickman_with_lines(frame_sim, PERSON_X, PERSON_Y, is_active=is_moving)
        cv2.line(frame_sim, (int(robot_sim_x), int(robot_sim_y)), (PERSON_X, PERSON_Y), robot_color, 2)
        draw_robot_star(frame_sim, (int(robot_sim_x), int(robot_sim_y)), 20, robot_color)
        cv2.putText(frame_sim, f"STATUS: {status_msg}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, robot_color, 2)
        cv2.putText(frame_sim, f"JARAK Y: {dist_y:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Simulasi Robot", frame_sim)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            exit_signal = True
            break

    if serial_conn: 
        try:
            serial_conn.write("VEL,0.00,0.00\n".encode())
            serial_conn.close()
        except: pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    t = threading.Thread(target=camera_processing_thread)
    t.daemon = True
    t.start()
    main_simulation_loop()