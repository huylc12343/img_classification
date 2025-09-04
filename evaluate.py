import os
from random import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from tensorflow.keras.models import load_model
from PIL import Image
from tqdm import tqdm
import random
# ===== CẤU HÌNH =====
MODEL_PATH = "new_label_ResNet50/Model_ResNet50.h5"  # Đường dẫn đến mô hình đã huấn luyện
TEST_DIR = "data/test"  # Thư mục chứa ảnh test, mỗi class là một folder con
samples_per_class = 100 # None để lấy tất cả ảnh trong mỗi class
TARGET_SIZE = (224, 224)
CLASS_NAMES = sorted([d for d in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, d))])
label_map = {name: idx for idx, name in enumerate(CLASS_NAMES)}
idx_to_label = {v: k for k, v in label_map.items()}

# ===== LOAD ẢNH TEST =====
def load_test_data(samples_per_class=None):
    images, labels, paths = [], [], []
    print("📂 Đang load ảnh test từ từng class...")

    for class_name in tqdm(CLASS_NAMES, desc="Lớp"):
        class_path = os.path.join(TEST_DIR, class_name)
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if samples_per_class:
            image_files = random.sample(image_files, min(samples_per_class, len(image_files)))

        for file in tqdm(image_files, desc=f"Đọc {class_name}", leave=False):
            img_path = os.path.join(class_path, file)
            try:
                img = Image.open(img_path).convert("RGB")
                img = img.resize(TARGET_SIZE)
                img = np.array(img) / 255.0
                images.append(img)
                labels.append(label_map[class_name])
                paths.append(img_path)
            except Exception as e:
                print(f"⚠️ Lỗi khi đọc {img_path}: {e}")

    return np.array(images), np.array(labels), paths

# ===== ĐÁNH GIÁ MÔ HÌNH =====
def evaluate():
    print("🔄 Đang tải mô hình...")
    model = load_model(MODEL_PATH)

    print("📥 Đang tải ảnh kiểm tra...")
    X_test, y_true, paths = load_test_data(samples_per_class)
    print(f"✅ Đã load {len(X_test)} ảnh")

    print("🤖 Đang dự đoán...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)
    print(f"\n🎯 Accuracy: {acc * 100:.2f}%")

    # Classification report
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # Hiển thị ảnh sai
    wrong = [(p, t, pr) for p, t, pr in zip(paths, y_true, y_pred) if t != pr]
    print(f"\n❌ {len(wrong)} ảnh dự đoán sai. Một số ví dụ:")
    for i, (img_path, true_label, pred_label) in enumerate(wrong[:10]):
        print(f"[{i+1}] {img_path} | GT: {idx_to_label[true_label]} --> Predict: {idx_to_label[pred_label]}")

# ===== CHẠY CHƯƠNG TRÌNH =====
if __name__ == "__main__":
    evaluate()
