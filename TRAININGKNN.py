import numpy as np
import os
import time
import pickle 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score, classification_report

DATASET_ROOT_FOLDER = "gesture_finaldataset" 
MODEL_FILENAME = "knn_gesture_manhattan.pkl" # Nama file dibedakan agar tidak menimpa model Euclidean
SCALER_FILENAME = "scaler_for_knn.pkl"
TEST_SIZE_PERCENT = 0.20 
RANDOM_STATE_SEED = 42
K_VALUE_MANUAL = 7 

def load_and_prepare_data(root_folder):
    ALL_DATA, LABEL_MAP, label_counter = [], {}, 0
    print("--- 1. Memuat Data Vektor Gestur ---")
    
    sorted_labels = sorted(os.listdir(root_folder))
    
    for label_name in sorted_labels:
        label_path = os.path.join(root_folder, label_name)
        if os.path.isdir(label_path):
            data_file_name = f"{label_name}_all_vector_data.npy"
            data_file_path = os.path.join(label_path, data_file_name)
            
            if os.path.exists(data_file_path):
                data_array = np.load(data_file_path) 
                data_array[:, -1] = label_counter 
                ALL_DATA.append(data_array)
                LABEL_MAP[label_counter] = label_name
                label_counter += 1
                print(f"  [✅] Dimuat: {label_name} ({data_array.shape[0]} sampel)")
    
    if not ALL_DATA: raise FileNotFoundError("Tidak ada file data .npy yang ditemukan.")

    FULL_DATASET = np.concatenate(ALL_DATA, axis=0)
    X_features, Y_labels = FULL_DATASET[:, :-1], FULL_DATASET[:, -1]
    
    print("\n--- 1.1 Standardisasi Fitur ---")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)
    
    # Simpan scaler (Scaler ini bisa dipakai untuk kedua model, Euclidean/Manhattan)
    with open(SCALER_FILENAME, 'wb') as file:
        pickle.dump(scaler, file)
    
    return X_scaled, Y_labels, LABEL_MAP

def train_and_evaluate_knn_manhattan(X, Y, test_size, k_value, model_filename, label_map):
    print("\n--- 2. Pembagian Data & Pelatihan ---")
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=RANDOM_STATE_SEED, stratify=Y
    )

    print(f"Training Set: {X_train.shape[0]} sampel")
    
    # --- PERUBAHAN UTAMA DISINI ---
    # Menggunakan metric='manhattan' (p=1 untuk Minkowski distance setara dengan Manhattan)
    print(f"\n--- 2.1 Melatih Model KNN (K={k_value}, Metric='manhattan') ---")
    knn_model = KNeighborsClassifier(n_neighbors=k_value, metric='manhattan', n_jobs=-1) 
    
    start_time_train = time.time()
    knn_model.fit(X_train, Y_train)
    end_time_train = time.time()
    print(f"✅ Pelatihan Selesai. ⏳ Waktu Training: {end_time_train - start_time_train:.4f} detik")

    print("\n--- 3. Evaluasi & Metrics (Manhattan) ---")
    Y_pred = knn_model.predict(X_test)
    
    # 1. Akurasi
    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"🏆 AKURASI MODEL (Manhattan): {accuracy * 100:.2f}%")
    
    # 2. Classification Report (F1 Score, Precision, Recall)
    target_names = [label_map[i] for i in range(len(label_map))]
    print("\n📊 Classification Report:")
    print(classification_report(Y_test, Y_pred, target_names=target_names))

    # 3. Insight Jarak Manhattan
    print("\n--- 4. Insight Jarak Manhattan (Contoh 3 Sampel Test) ---")
    distances, indices = knn_model.kneighbors(X_test[:3])
    
    for i in range(3):
        true_lbl = label_map[Y_test[i]]
        pred_lbl = label_map[Y_pred[i]]
        # Format angka jarak
        dist_str = ", ".join([f"{d:.2f}" for d in distances[i]])
        print(f"Sampel {i+1} | Asli: {true_lbl} -> Prediksi: {pred_lbl}")
        print(f"   📏 Jarak Manhattan: [{dist_str}]")

    with open(model_filename, 'wb') as file:
        pickle.dump(knn_model, file)
    print(f"\n💾 Model KNN Manhattan berhasil disimpan sebagai: {model_filename}")

if __name__ == "__main__":
    try:
        X, Y, LABEL_MAP = load_and_prepare_data(DATASET_ROOT_FOLDER)
        
        if X is not None:
            train_and_evaluate_knn_manhattan(X, Y, TEST_SIZE_PERCENT, K_VALUE_MANUAL, MODEL_FILENAME, LABEL_MAP)
            
    except Exception as e:
        print(f"ERROR: {e}")