import os
import zipfile
import cv2
import numpy as np
from sklearn.utils import shuffle
import tensorflow as tf
from keras import layers, models, optimizers

# ==============================================================================
# 1. KONFIGURASI PATH & PARAMETER
# ==============================================================================
ZIP_PATH = r"C:\Users\Asus\Documents\Tensorflow\Data_train_test_CNN.zip"  # Sesuaikan nama file .zip Anda
EXTRACT_DIR = r"C:\Users\Asus\Documents\Tensorflow\Data Set Intel"
MODEL_OUTPUT_PATH = r"C:\Users\Asus\Documents\Tensorflow\model_intel_cnn.keras"

IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 15

# ==============================================================================
# 2. EKSTRAKSI FILE ZIP OTOMATIS & DETEKSI FOLDER KELAS
# ==============================================================================
TARGET_CLASSES = {'buildings', 'forest', 'glacier', 'mountain', 'sea', 'street'}

def find_dataset_folders(base_dir):
    found_folders = []
    for root, dirs, files in os.walk(base_dir):
        # Cek apakah folder ini mengandung minimal 3 sub-folder kelas dataset
        matched = TARGET_CLASSES.intersection(set(d.lower() for d in dirs))
        if len(matched) >= 3:
            found_folders.append(root)
    return found_folders

os.makedirs(EXTRACT_DIR, exist_ok=True)
detected = find_dataset_folders(EXTRACT_DIR)

# Jika belum ada folder kelas di EXTRACT_DIR, ekstrak ulang dari ZIP_PATH
if not detected:
    print(f"Mengekstrak {ZIP_PATH} ke {EXTRACT_DIR}...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Ekstraksi selesai.")
    detected = find_dataset_folders(EXTRACT_DIR)

if not detected:
    raise FileNotFoundError(
        f"Folder berisi kelas {TARGET_CLASSES} tidak ditemukan di dalam {ZIP_PATH}!"
    )

# Pisahkan folder train dan test berdasarkan nama path-nya
train_dir = None
test_dir = None

for folder in detected:
    folder_lower = os.path.basename(folder).lower()
    if 'test' in folder_lower or 'val' in folder_lower:
        test_dir = folder
    elif 'train' in folder_lower:
        train_dir = folder

# Jika nama folder bukan 'train'/'test', tentukan berdasarkan jumlah file terbanyak = train
if train_dir is None:
    detected.sort(key=lambda f: sum(len(files) for _, _, files in os.walk(f)), reverse=True)
    train_dir = detected[0]
    if len(detected) > 1 and test_dir is None:
        test_dir = detected[1]

print(f"Folder Train terdeteksi: {train_dir}")
print(f"Folder Test terdeteksi : {test_dir}")

# ==============================================================================
# 3. FUNGSI PEMUATAN DATA (SESUAI MODUL)
# ==============================================================================
LABEL_MAP = {
    'buildings': 0,
    'forest': 1,
    'glacier': 2,
    'mountain': 3,
    'sea': 4,
    'street': 5
}

def get_images(directory):
    images = []
    labels = []
    
    for label_name in os.listdir(directory):
        label_folder = os.path.join(directory, label_name)
        if not os.path.isdir(label_folder) or label_name not in LABEL_MAP:
            continue
            
        label_id = LABEL_MAP[label_name]
        for image_file in os.listdir(label_folder):
            image_path = os.path.join(label_folder, image_file)
            image = cv2.imread(image_path)
            if image is None:
                continue
            image = cv2.resize(image, IMAGE_SIZE)
            images.append(image)
            labels.append(label_id)
            
    return shuffle(images, labels, random_state=817328462)

print("Memuat dan memproses gambar training...")
Train_Images, Train_Labels = get_images(train_dir)
Train_Images = np.array(Train_Images, dtype=np.float32) / 255.0  # Normalisasi piksel [0, 1]
Train_Labels = np.array(Train_Labels)

print(f"Total data training: {Train_Images.shape[0]} gambar, dimensi: {Train_Images.shape[1:]}")

val_data = None
if test_dir and os.path.exists(test_dir):
    print("Memuat dan memproses gambar validasi (seg_test)...")
    Test_Images, Test_Labels = get_images(test_dir)
    Test_Images = np.array(Test_Images, dtype=np.float32) / 255.0
    Test_Labels = np.array(Test_Labels)
    val_data = (Test_Images, Test_Labels)

# ==============================================================================
# 4. ARSITEKTUR MODEL CNN
# ==============================================================================
model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),
    
    # Blok Konvolusi 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    
    # Blok Konvolusi 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    
    # Blok Konvolusi 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    
    # Klasifikasi (Fully Connected)
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(6, activation='softmax')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================================================================
# 5. TRAINING & PENYIMPANAN MODEL (.keras)
# ==============================================================================
print("\nMemulai proses training...")
history = model.fit(
    Train_Images,
    Train_Labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=val_data if val_data else None,
    validation_split=0.0 if val_data else 0.2
)

model.save(MODEL_OUTPUT_PATH)
print(f"\nSelesai! Model berhasil disimpan ke: {MODEL_OUTPUT_PATH}")