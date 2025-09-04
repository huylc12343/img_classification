import os
import json
import csv
import numpy as np
import random
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

# === Cấu hình ===
BASE_SAVE_DIR = "Model_CNN25"
os.makedirs(BASE_SAVE_DIR, exist_ok=True)
TRAIN_DIR = "data/train"
VAL_DIR = "data/validation"
MODEL_PATH = os.path.join(BASE_SAVE_DIR, "Model_CNN.h5")
USED_IMAGES_PATH = os.path.join(BASE_SAVE_DIR, "used_images.json")
HISTORY_TXT_PATH = os.path.join(BASE_SAVE_DIR, "history_train.txt")
HISTORY_JSON_PATH = os.path.join(BASE_SAVE_DIR, "history_detailed.json")
HISTORY_CSV_PATH = os.path.join(BASE_SAVE_DIR, "history_detailed.csv")
TARGET_SIZE = (224, 224)
EPOCHS = 10
SAMPLES_PER_CLASS_TRAIN = 80
SAMPLES_PER_CLASS_VAL = 20

all_train_acc = []
all_val_acc = []

# === Lưu và tải ===
def load_used_images():
    if os.path.exists(USED_IMAGES_PATH):
        with open(USED_IMAGES_PATH, "r") as f:
            return set(json.load(f))
    return set()

def save_used_images(used_images):
    with open(USED_IMAGES_PATH, "w") as f:
        json.dump(list(used_images), f)

def load_history():
    global all_train_acc, all_val_acc
    if os.path.exists(HISTORY_TXT_PATH):
        with open(HISTORY_TXT_PATH, "r") as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split(";")
            if len(parts) == 4:
                _, _, acc, val_acc = parts
                all_train_acc.append(float(acc))
                all_val_acc.append(float(val_acc))
        return len(set([line.split(";")[0] for line in lines])) + 1
    return 1

def append_history_txt(batch_num, train_acc, val_acc):
    with open(HISTORY_TXT_PATH, "a") as f:
        for epoch_idx, (t_acc, v_acc) in enumerate(zip(train_acc, val_acc), 1):
            f.write(f"{batch_num};{epoch_idx};{t_acc};{v_acc}\n")

def save_detailed_history_json(batch_num, history):
    history_dict = {
        "batch": batch_num,
        "epochs": []
    }
    for epoch_idx in range(len(history.history['accuracy'])):
        history_dict["epochs"].append({
            "epoch": epoch_idx + 1,
            "accuracy": history.history['accuracy'][epoch_idx],
            "val_accuracy": history.history['val_accuracy'][epoch_idx],
            "loss": history.history['loss'][epoch_idx],
            "val_loss": history.history['val_loss'][epoch_idx],
        })
    if os.path.exists(HISTORY_JSON_PATH):
        with open(HISTORY_JSON_PATH, "r") as f:
            data = json.load(f)
    else:
        data = []
    data.append(history_dict)
    with open(HISTORY_JSON_PATH, "w") as f:
        json.dump(data, f, indent=4)

def save_detailed_history_csv(batch_num, history):
    file_exists = os.path.exists(HISTORY_CSV_PATH)
    with open(HISTORY_CSV_PATH, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(["Batch", "Epoch", "Accuracy", "Val_Accuracy", "Loss", "Val_Loss"])
        for epoch_idx in range(len(history.history['accuracy'])):
            writer.writerow([
                batch_num,
                epoch_idx + 1,
                history.history['accuracy'][epoch_idx],
                history.history['val_accuracy'][epoch_idx],
                history.history['loss'][epoch_idx],
                history.history['val_loss'][epoch_idx]
            ])

def read_images(path, used_images, samples_per_class, label_map):
    images, labels, new_used = [], [], set()
    for class_name, class_id in label_map.items():
        class_path = os.path.join(path, class_name)
        class_images = [os.path.join(class_path, f) for f in os.listdir(class_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png')) and
                        os.path.join(class_path, f) not in used_images]
        if len(class_images) < samples_per_class:
            print(f"❌ Class '{class_name}' không đủ ảnh: cần {samples_per_class}, có {len(class_images)}.")
            return np.array([]), np.array([]), set()
        random.shuffle(class_images)
        selected = class_images[:samples_per_class]
        for img_path in selected:
            try:
                img = Image.open(img_path).convert("RGB").resize(TARGET_SIZE)
                images.append(np.array(img) / 255.0)
                labels.append(class_id)
                new_used.add(img_path)
            except Exception as e:
                print(f"Lỗi ảnh {img_path}: {e}")
    return np.array(images), np.array(labels), new_used

def load_or_create_model(num_classes):
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        if model.output_shape[-1] != num_classes:
            print("⚠️ Output layer không khớp, tạo lại model.")
        else:
            model.compile(optimizer=Adam(learning_rate=1e-4),
                          loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            return model
    model = Sequential([
        Input(shape=(224, 224, 3)),
        Conv2D(32, (3, 3), activation='relu'), BatchNormalization(), MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'), BatchNormalization(), MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'), BatchNormalization(), Dropout(0.3), MaxPooling2D(2, 2),
        Conv2D(256, (3, 3), activation='relu'), BatchNormalization(), Dropout(0.3), MaxPooling2D(2, 2),
        Conv2D(256, (3, 3), activation='relu'), BatchNormalization(), Dropout(0.4), MaxPooling2D(2, 2),
        Flatten(),
        Dense(256, activation='relu'), Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def plot_overall_accuracy(train_acc, val_acc, filename='training_progress.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_acc)+1), train_acc, 'r', label='Train Acc')
    plt.plot(range(1, len(val_acc)+1), val_acc, 'b', label='Val Acc')
    plt.title("Training Accuracy over Batches")
    plt.xlabel("Batch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_SAVE_DIR, filename))
    plt.close()

if __name__ == "__main__":
    used_images = load_used_images()
    batch_num = load_history()
    class_names = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
    label_map = {name: i for i, name in enumerate(class_names)}
    model = load_or_create_model(len(class_names))

    while True:
        print(f"\n📦 Batch {batch_num} - Đọc ảnh mới...")
        X_train, y_train, new_train_used = read_images(TRAIN_DIR, used_images, SAMPLES_PER_CLASS_TRAIN, label_map)
        X_val, y_val, new_val_used = read_images(VAL_DIR, used_images, SAMPLES_PER_CLASS_VAL, label_map)

        if len(X_train) == 0 or len(X_val) == 0:
            print("✅ Không còn đủ ảnh mới. Kết thúc huấn luyện.")
            plot_overall_accuracy(all_train_acc, all_val_acc)
            break

        print(f"📊 Tổng ảnh batch {batch_num}: {len(X_train) + len(X_val)} (Train: {len(X_train)}, Val: {len(X_val)})")
        print(f"🚀 Huấn luyện trên batch {batch_num}...")
        history = model.fit(X_train, y_train, epochs=EPOCHS, validation_data=(X_val, y_val))

        all_train_acc.append(history.history['accuracy'][-1])
        all_val_acc.append(history.history['val_accuracy'][-1])

        append_history_txt(batch_num, history.history['accuracy'], history.history['val_accuracy'])
        save_detailed_history_json(batch_num, history)
        save_detailed_history_csv(batch_num, history)

        used_images.update(new_train_used | new_val_used)
        save_used_images(used_images)

        model.save(MODEL_PATH)
        print(f"💾 Đã lưu mô hình sau batch {batch_num}")
        batch_num += 1
