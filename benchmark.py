import os
import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

# Cấu hình
TEST_DIR = "data/validation"
TARGET_SIZE = (224, 224)
SAMPLES_PER_CLASS = 100
BATCH_SIZE = 16
EPOCHS = 1
CLASS_NAMES = sorted([d for d in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, d))])
label_map = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Load ảnh test
def load_test_data():
    images, labels = [], []
    print("📥 Đang load dữ liệu test...")
    for class_name in tqdm(CLASS_NAMES, desc="🔍 Đọc ảnh test theo lớp"):
        class_path = os.path.join(TEST_DIR, class_name)
        image_files = os.listdir(class_path)[:SAMPLES_PER_CLASS]
        for file in image_files:
            try:
                img = Image.open(os.path.join(class_path, file)).convert("RGB").resize(TARGET_SIZE)
                images.append(np.array(img) / 255.0)
                labels.append(label_map[class_name])
            except:
                pass
    return np.array(images), np.array(labels)

# Đánh giá model sau khi fine-tune
def evaluate_finetune(model_path, model_name, X_test, y_true):
    print(f"\n🔧 Fine-tuning model: {model_name}")
    model = load_model(model_path)

    model.compile(optimizer=Adam(1e-4), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    depth = len(model.layers)
    total_params = model.count_params()

    # RAM trước huấn luyện
    process = psutil.Process(os.getpid())
    ram_before = process.memory_info().rss

    # Huấn luyện tiếp 1 epoch
    start_train = time.time()
    model.fit(X_test, y_true, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    train_time = time.time() - start_train

    # RAM sau huấn luyện
    ram_after = process.memory_info().rss
    ram_used = (ram_after - ram_before) / (1024 * 1024)

    # Dự đoán với progress bar
    print(f"📈 Đang dự đoán nhãn...")
    y_probs = []
    for i in tqdm(range(0, len(X_test), BATCH_SIZE), desc="🔮 Predict"):
        batch = X_test[i:i+BATCH_SIZE]
        y_probs_batch = model.predict(batch, verbose=0)
        y_probs.extend(y_probs_batch)

    y_probs = np.array(y_probs)
    y_pred = np.argmax(y_probs, axis=1)

    # Báo cáo đánh giá
    loss, acc = model.evaluate(X_test, y_true, verbose=0)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)

    return {
        "Model": model_name,
        "Accuracy": f"{acc*100:.2f}%",
        "Loss": f"{loss:.4f}",
        "Precision": f"{report['macro avg']['precision']:.4f}",
        "Recall": f"{report['macro avg']['recall']:.4f}",
        "F1-score": f"{report['macro avg']['f1-score']:.4f}",
        "Train Time (1 epoch)": f"{train_time:.2f} s",
        "Depth / Layers": depth,
        "Parameters": f"{total_params:,}",
        "Model Size (MB)": round(os.path.getsize(model_path) / (1024 * 1024), 2),
        "RAM Used (MB)": round(ram_used, 2),
        "CPU Usage (%)": psutil.cpu_percent(interval=1)
    }

# Chạy đánh giá
def compare_models():
    X_test, y_true = load_test_data()

    models = [
        ("new_label_CNN25/Model_CNN.h5", "CNN"),
        ("new_label_ResNet50/Model_ResNet50.h5", "ResNet50")
    ]

    print("\n🚀 Đang đánh giá các mô hình với fine-tune 1 epoch:")
    results = []

    for path, name in tqdm(models, desc="📊 Đánh giá mô hình", unit="mô hình"):
        result = evaluate_finetune(path, name, X_test, y_true)
        results.append(result)

    df = pd.DataFrame(results)

    print("\n📊 BẢNG ĐÁNH GIÁ SAU KHI TIẾP TỤC HUẤN LUYỆN (1 EPOCH):")
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    plt.title("So sánh mô hình sau khi fine-tune 1 epoch", fontsize=14, weight='bold')
    plt.savefig("benchmark_finetune_1epoch.png", bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    compare_models()
