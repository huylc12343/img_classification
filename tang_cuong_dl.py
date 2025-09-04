import os
import cv2
import numpy as np
import random
from tqdm import tqdm
import json

# ==================== CẤU HÌNH ====================
# Thư mục GỐC chứa các folder nhãn. Ví dụ: D:/DATN/img_classification/output_images
INPUT_ROOT = 'D:\\DATN\\FINAL_DATN\\output_images\\thuy_loi'
# Thư mục DUY NHẤT để lưu tất cả ảnh đã tăng cường
OUTPUT_ROOT = 'du_lieu_tang_cuong'
# File log để không xử lý lại ảnh đã xử lý
LOG_FILE = os.path.join(OUTPUT_ROOT, 'processed_images_log.json')
# File JSON để lưu nhãn cho từng ảnh
LABEL_FILE = os.path.join(OUTPUT_ROOT, 'labels.json')
# Kích thước ảnh đầu ra 
IMAGE_SIZE = (224, 224)

# ==================== CÁC HÀM AUGMENT (ĐÃ TĂNG CƯỜNG ĐỘ) ====================
BORDER_MODE = cv2.BORDER_REFLECT_101
def horizontal_flip(img): return cv2.flip(img, 1)
def random_rotate(img):
    angle = random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderMode=BORDER_MODE)
def random_zoom(img):
    scale = random.uniform(0.5, 1.5)
    h, w = img.shape[:2]
    if scale > 1.0:
        new_h, new_w = int(h / scale), int(w / scale)
        crop_y, crop_x = (h - new_h) // 2, (w - new_w) // 2
        cropped_img = img[crop_y:crop_y+new_h, crop_x:crop_x+new_w]
        return cv2.resize(cropped_img, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_h, pad_w = (h - new_h) // 2, (w - new_w) // 2
        return cv2.copyMakeBorder(resized, pad_h, h-new_h-pad_h, pad_w, w-new_w-pad_w, borderType=BORDER_MODE)
def shift(img):
    h, w = img.shape[:2]
    dx = int(random.uniform(-0.1, 0.1) * w); dy = int(random.uniform(-0.1, 0.1) * h)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=BORDER_MODE)

def adjust_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # THAY ĐỔI: Phạm vi rộng hơn, tương đương ~±2 stops trong nhiếp ảnh
    factor = random.uniform(0.25, 4.0)
    v = np.clip(v.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    final_hsv = cv2.merge((h, s, v))
    return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

def add_gaussian_noise(img):
    noise = np.random.normal(0, 15, img.shape)
    noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255)
    return noisy_img.astype(np.uint8)

def random_crop_and_zoom(img):
    h, w = img.shape[:2]
    # THAY ĐỔI: Scale rộng hơn để crop mạnh hơn, cho phép zoom lớn hơn
    scale = random.uniform(0.5, 1.0)
    crop_h, crop_w = int(h * scale), int(w * scale)
    y, x = random.randint(0, h - crop_h), random.randint(0, w - crop_w)
    cropped_img = img[y:y+crop_h, x:x+crop_w]
    return cv2.resize(cropped_img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

# ==================== CHỌN CÁC PHƯƠNG PHÁP TĂNG CƯỜNG ====================
augmentations = {
    "flip_h": horizontal_flip,
    "rotate": random_rotate,
    "crop_zoom": random_crop_and_zoom,
    "brightness": adjust_brightness,
    "noise": add_gaussian_noise
}
# ==============================================================================

# ==================== Tải và Lưu Log/Labels ====================
os.makedirs(OUTPUT_ROOT, exist_ok=True)
def load_json(filepath, default_value):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            try: return json.load(f)
            except json.JSONDecodeError: return default_value
    return default_value

def save_json(filepath, data):
    with open(filepath, 'w') as f: json.dump(data, f, indent=4)

processed_images = set(load_json(LOG_FILE, []))
labels_manifest = load_json(LABEL_FILE, {})

# ==================== XỬ LÝ CHÍNH ====================
all_image_paths = []
print("🔍 Đang thu thập tất cả ảnh...")
for label in os.listdir(INPUT_ROOT):
    label_path = os.path.join(INPUT_ROOT, label)
    if not os.path.isdir(label_path): continue
    for root, _, files in os.walk(label_path):
        for fname in files:
            if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                full_path = os.path.join(root, fname)
                relative_path = os.path.relpath(full_path, INPUT_ROOT)
                if relative_path not in processed_images:
                    base_fname = os.path.splitext(fname)[0]
                    all_image_paths.append((full_path, label, relative_path, base_fname))

random.shuffle(all_image_paths)
print(f"Đã xáo trộn. Sẵn sàng xử lý {len(all_image_paths)} ảnh mới.")

if not labels_manifest:
    global_counter = 0
else:
    indices = [int(f.split('_')[-1].split('.')[0]) for f in labels_manifest.keys() if f.split('_')[-1].split('.')[0].isdigit()]
    global_counter = max(indices) + 1 if indices else 0

print(f"🚀 Bắt đầu tăng cường. Lưu từ index {global_counter}.")

for img_path, label, relative_path, base_fname in tqdm(all_image_paths, desc="Tổng tiến trình"):
    try:
        img = cv2.imread(img_path)
        if img is None: continue
        img_resized = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

        for aug_name, aug_func in augmentations.items():
            augmented_img = aug_func(img_resized.copy())
            output_filename = f"{label}_{base_fname}_{aug_name}_{global_counter}.jpg"
            output_path = os.path.join(OUTPUT_ROOT, output_filename)
            cv2.imwrite(output_path, augmented_img)
            labels_manifest[output_filename] = label
            global_counter += 1
        
        processed_images.add(relative_path)
    except Exception as e:
        print(f"Lỗi khi xử lý file {img_path}: {e}")

save_json(LOG_FILE, list(processed_images))
save_json(LABEL_FILE, labels_manifest)

print(f"\n✅ Tăng cường dữ liệu hoàn tất. Tổng cộng có {len(labels_manifest)} ảnh trong thư mục {OUTPUT_ROOT}.")