import os
import shutil
import random
import json
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Thư mục gốc chứa ảnh theo class ban đầu
SOURCE_DIR = "preprocess"
# Thư mục đích sau khi tách
DEST_DIR = "data"
# File log ghi thông tin ảnh đã xử lý
USED_FILE = "data/used_images.json"

SPLITS = ['train', 'validation', 'test']
SPLIT_RATIOS = [0.8, 0.1, 0.1]  # train, val, test
random.seed(42)

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_used_images():
    if os.path.exists(USED_FILE):
        with open(USED_FILE, "r") as f:
            return json.load(f)
    return []

def save_used_images(used_images):
    with open(USED_FILE, "w") as f:
        json.dump(used_images, f, indent=2)

def split_and_copy():
    used_images = load_used_images()
    used_set = set((item['class'], item['filename']) for item in used_images)

    class_names = sorted([d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))])
    
    for class_name in class_names:
        class_dir = os.path.join(SOURCE_DIR, class_name)
        all_images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        new_images = [f for f in all_images if (class_name, f) not in used_set]
        new_images = sorted(new_images)

        if not new_images:
            print(f"⚠️ Không có ảnh mới trong class '{class_name}', bỏ qua.")
            continue

        train_imgs, testval_imgs = train_test_split(new_images, test_size=(1 - SPLIT_RATIOS[0]), random_state=42)
        val_imgs, test_imgs = train_test_split(testval_imgs, test_size=(SPLIT_RATIOS[2] / (SPLIT_RATIOS[1] + SPLIT_RATIOS[2])), random_state=42)

        datasets = {
            'train': train_imgs,
            'validation': val_imgs,
            'test': test_imgs
        }

        for split in SPLITS:
            dest_class_dir = os.path.join(DEST_DIR, split, class_name)
            create_dir(dest_class_dir)
            print(f"📁 Đang xử lý class '{class_name}' -> {split} ({len(datasets[split])} ảnh):")
            for img_name in tqdm(datasets[split], desc=f"{class_name} - {split}", ncols=80):
                src_path = os.path.join(class_dir, img_name)
                dest_path = os.path.join(dest_class_dir, img_name)
                shutil.copy2(src_path, dest_path)
                used_images.append({"filename": img_name, "class": class_name, "split": split})

        print(f"✅ Đã xử lý {len(new_images)} ảnh mới cho class '{class_name}' "
              f"-> {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test.\n")

    save_used_images(used_images)

if __name__ == "__main__":
    split_and_copy()
    print("🎉 Hoàn tất chia ảnh và lưu thông tin vào used_images.json")
