import numpy as np
import cv2
import os
import mediapipe as mp
import time 

# --- KONFIGURASI PENTING ---
W, H = 640, 480
CAMERA_ID = 0 
DATASET_ROOT_FOLDER = "geture_dataset" 
current_label_name = "gestur_darma" # 👈 Ganti nama gestur ini setiap kali merekam baru
current_label = 1 
VALID_AREA_MARGIN = 0.1 # Tangan harus berada di dalam 80% area tengah
CAPTURE_INTERVAL_SEC = 0.5 # Ambil sampel setiap 0.5 detik (Frame Timing)
STABILITY_THRESHOLD_SEC = 0.5 # 👈 AMBANG BATAS STABILITAS: Tangan harus stabil di area valid selama 1 detik

# Inisialisasi Webcam
cap = cv2.VideoCapture(CAMERA_ID)
if not cap.isOpened():
    raise IOError(f"❌ Gagal membuka webcam dengan ID {CAMERA_ID}. Cek koneksi kamera atau CAMERA_ID.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ==============================================================================
# FUNGSI UTILITAS & EKSTRAKSI FITUR (Tidak Berubah)
# ==============================================================================

def setup_dataset_folders(root_folder, label_name):
    """Membuat struktur folder untuk dataset."""
    label_path = os.path.join(root_folder, label_name)
    os.makedirs(label_path, exist_ok=True)
    os.makedirs(os.path.join(label_path, "rgb"), exist_ok=True) 
    os.makedirs(os.path.join(label_path, "landmarks"), exist_ok=True) 
    print(f"📁 Folder dataset siap di: {label_path}")
    return label_path

def extract_features_mediapipe(rgb_frame, hands_model, W, H, margin):
    """
    Melakukan deteksi pose tangan dengan MediaPipe dan validasi posisi.
    """
    if rgb_frame is None:
        return np.zeros(21 * 3, dtype=np.float32), (0, 0, 0, 0), False, None
    
    rgb_for_mp = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
    rgb_for_mp.flags.writeable = False 

    results = hands_model.process(rgb_for_mp)
    
    rgb_for_mp.flags.writeable = True

    landmarks_list = []
    bbox = (0, 0, 0, 0)
    is_hand_valid = False
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        xmin, ymin = W, H
        xmax, ymax = 0, 0
        
        for landmark in hand_landmarks.landmark:
            landmarks_list.extend([landmark.x, landmark.y, landmark.z]) 
            
            px, py = int(landmark.x * W), int(landmark.y * H)
            
            xmin = min(xmin, px)
            ymin = min(ymin, py)
            xmax = max(xmax, px)
            ymax = max(ymax, py)

        bbox = (xmin, ymin, xmax, ymax)
        
        # Validasi Posisi Tangan
        margin_x = int(W * margin)
        margin_y = int(H * margin)
        
        is_inside_valid_area = (xmin > margin_x and xmax < W - margin_x and
                                ymin > margin_y and ymax < H - margin_y)
        
        is_hand_valid = is_inside_valid_area
        
    features = np.array(landmarks_list, dtype=np.float32)
    if features.size == 0:
        features = np.zeros(21 * 3, dtype=np.float32) 
        
    return features, bbox, is_hand_valid, results

# ==============================================================================
# LOOP AKUISISI DATASET OTOMATIS DENGAN THRESHOLD STABILITAS
# ==============================================================================

label_folder_path = setup_dataset_folders(DATASET_ROOT_FOLDER, current_label_name)
rgb_save_path = os.path.join(label_folder_path, "rgb")
landmarks_save_path = os.path.join(label_folder_path, "landmarks") 
sample_counter = 0

# Inisialisasi Timer
last_capture_time = time.time() 
stability_start_time = None # Waktu ketika tangan pertama kali masuk ke area valid

data_samples = []

print(f"\n🚀 Memulai Akuisisi Otomatis untuk Gestur: {current_label_name} (Label {current_label}).")
print(f"Interval Sampling: {CAPTURE_INTERVAL_SEC} detik.")
print(f"Ambang Batas Stabilitas: {STABILITY_THRESHOLD_SEC} detik.")
print("Tekan 'Q' untuk keluar.")

try:
    while True:
        current_time = time.time() 
        ret, rgb_frame = cap.read()
        if not ret: break
        
        rgb_frame = cv2.flip(rgb_frame, 1) 
        
        features, (xmin, ymin, xmax, ymax), is_valid, results = \
            extract_features_mediapipe(rgb_frame, hands, W, H, VALID_AREA_MARGIN)
        
        # --- LOGIKA STABILITAS ---
        if is_valid:
            if stability_start_time is None:
                # Tangan baru masuk area valid
                stability_start_time = current_time
            
            # Hitung durasi stabil
            stability_duration = current_time - stability_start_time
        else:
            # Tangan tidak valid, reset timer stabilitas
            stability_start_time = None
            stability_duration = 0
            
        is_stable = stability_duration >= STABILITY_THRESHOLD_SEC
        
        # --- VISUALISASI ---
        display_img = rgb_frame.copy()
        
        # Gambar Area Valid
        margin_x = int(W * VALID_AREA_MARGIN)
        margin_y = int(H * VALID_AREA_MARGIN)
        cv2.rectangle(display_img, (margin_x, margin_y), (W - margin_x, H - margin_y), (0, 255, 0), 1)
        
        # Tentukan warna Bounding Box
        if is_stable:
            color_bbox = (255, 255, 0) # Cyan/Kuning: Stable and Ready
        elif is_valid:
            color_bbox = (0, 165, 255) # Orange: Valid but not stable yet
        else:
            color_bbox = (0, 0, 255) # Merah: Not Valid

        cv2.rectangle(display_img, (xmin, ymin), (xmax, ymax), color_bbox, 2)
        
        # Tampilkan Status
        status_text = f"STABLE: {stability_duration:.1f}/{STABILITY_THRESHOLD_SEC:.1f}s"
        if is_stable:
            capture_status = "✅ AUTO CAPTURE ON"
            status_color = (0, 255, 0)
        elif is_valid:
            capture_status = "⏳ Stabilizing..."
            status_color = (0, 165, 255)
        else:
            capture_status = "❌ MOVE HAND TO CENTER"
            status_color = (0, 0, 255)

        cv2.putText(display_img, f"GESTURE: {current_label_name} (Label {current_label})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display_img, f"SAMPLES: {sample_counter}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(display_img, capture_status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(display_img, status_text, (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)


        # Gambar Landmark
        if results and results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                display_img,
                results.multi_hand_landmarks[0],
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

        # ==================================================================
        # 🎯 LOGIKA PENGAMBILAN DATA OTOMATIS (Frame Timing + Stability Threshold)
        # ==================================================================
        # Ambil sampel jika:
        # 1. Tangan sudah stabil (melebihi stability threshold)
        # 2. Interval waktu (frame timing) telah tercapai
        if is_stable and (current_time - last_capture_time) >= CAPTURE_INTERVAL_SEC:
            
            # --- 1. Persiapan Gambar Landmark PNG ---
            landmark_png_img = np.zeros((H, W, 3), dtype=np.uint8) 
            if results and results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    landmark_png_img,
                    results.multi_hand_landmarks[0],
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())

            # 2. Simpan Vektor Fitur (Landmarks 63D + Label)
            data_point = np.append(features, current_label) 
            data_samples.append(data_point)
            
            # 3. Simpan Gambar RGB (dengan visualisasi)
            filename = f"{current_label_name}_{sample_counter:04d}.png"
            rgb_filepath = os.path.join(rgb_save_path, filename)
            cv2.imwrite(rgb_filepath, display_img)
            
            # 4. Simpan Gambar Landmark PNG
            landmark_png_filepath = os.path.join(landmarks_save_path, filename)
            cv2.imwrite(landmark_png_filepath, landmark_png_img)
            
            print(f"✅ Auto-Captured (Label {current_label}): RGB & Landmark Visual PNG ({filename})")
            sample_counter += 1
            last_capture_time = current_time # Reset frame timing timer
            
        # ==================================================================
        
        cv2.imshow("Dataset Acquisition (Stable Auto Mode)", display_img)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break

except KeyboardInterrupt:
    print("\nAkuisisi dihentikan secara manual.")
finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    
    # Menyimpan semua data fitur + label ke file .npy tunggal di akhir
    if data_samples:
        final_dataset_array = np.array(data_samples)
        final_save_path = os.path.join(label_folder_path, f"{current_label_name}_all_vector_data.npy")
        np.save(final_save_path, final_dataset_array)
        
        print("\n=======================================================")
        print(f"✅ Akuisisi Selesai. Total sampel disimpan: {sample_counter}")
        print(f"Data Vektor Final disimpan di:\n{final_save_path}")
        print("=======================================================")
    else:
        print("Tidak ada sampel data yang dicatat.")