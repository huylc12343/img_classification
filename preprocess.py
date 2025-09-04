import os
import cv2
from tqdm import tqdm

def preprocess_all_new_images(
    source_path: str,
    save_dir: str,
    target_size: tuple = (224, 224),
    processed_log_name: str = "processed_images.txt"
):
    """
    Quét một lần toàn bộ thư mục nguồn, tiền xử lý (resize) và lưu tất cả
    các ảnh chưa được xử lý vào thư mục đích.

    Args:
        source_path (str): Đường dẫn đến thư mục gốc chứa các thư mục con là các lớp.
        save_dir (str): Đường dẫn đến thư mục để lưu ảnh đã xử lý.
        target_size (tuple): Kích thước ảnh đầu ra.
        processed_log_name (str): Tên file log để ghi lại các ảnh đã xử lý.
    """
    print("Bắt đầu quá trình tiền xử lý...")
    
    # --- 1. KHỞI TẠO ---
    os.makedirs(save_dir, exist_ok=True)
    processed_log_path = os.path.join(save_dir, processed_log_name)

    # Đọc danh sách các ảnh đã được xử lý trước đó (chỉ đọc một lần)
    try:
        with open(processed_log_path, "r", encoding="utf-8") as f:
            processed_images = set(line.strip() for line in f)
        print(f"🔍 Đã tìm thấy và tải {len(processed_images)} ảnh trong log.")
    except FileNotFoundError:
        processed_images = set()
        print("🔍 Không tìm thấy file log, bắt đầu xử lý từ đầu.")

    # --- 2. THU THẬP TẤT CẢ CÁC ẢNH CHƯA XỬ LÝ ---
    unprocessed_tasks = []
    for class_name in os.listdir(source_path):
        class_path = os.path.join(source_path, class_name)
        if not os.path.isdir(class_path):
            continue

        # Dùng os.walk để quét hiệu quả tất cả các thư mục con
        for root, _, files in os.walk(class_path):
            for img_name in files:
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(root, img_name)
                    # Nếu ảnh chưa có trong log thì thêm vào danh sách cần xử lý
                    if img_path not in processed_images:
                        unprocessed_tasks.append((img_path, class_name))
    
    if not unprocessed_tasks:
        print("✅ Không có ảnh mới nào để xử lý. Mọi thứ đã được cập nhật.")
        return

    print(f"🚀 Tìm thấy tổng cộng {len(unprocessed_tasks)} ảnh mới cần xử lý.")

    # --- 3. XỬ LÝ VÀ LƯU ẢNH ---
    
    # Tạo bộ đếm cho tên file của mỗi lớp để tránh quét thư mục nhiều lần
    class_counters = {}
    
    # Mở file log ở chế độ ghi tiếp (append)
    with open(processed_log_path, "a", encoding="utf-8") as f_log:
        for img_path, class_name in tqdm(unprocessed_tasks, desc="Đang xử lý ảnh"):
            try:
                # Đọc và xử lý ảnh
                img = cv2.imread(img_path)
                if img is None:
                    print(f"\n⚠️ Bỏ qua ảnh lỗi hoặc không thể đọc: {img_path}")
                    continue
                
                img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

                # Chuẩn bị thư mục và tên file để lưu
                save_class_dir = os.path.join(save_dir, class_name)
                os.makedirs(save_class_dir, exist_ok=True)

                # Khởi tạo hoặc cập nhật bộ đếm cho lớp hiện tại
                if class_name not in class_counters:
                    # Tìm số thứ tự lớn nhất đã có để bắt đầu từ đó
                    existing_files = os.listdir(save_class_dir)
                    if not existing_files:
                        class_counters[class_name] = 0
                    else:
                        indices = [int(os.path.splitext(f)[0]) for f in existing_files if f.split('.')[0].isdigit()]
                        class_counters[class_name] = max(indices) if indices else 0
                
                # Tăng bộ đếm và tạo tên file mới
                class_counters[class_name] += 1
                save_filename = f"{class_counters[class_name]:05d}.jpg" # 00001.jpg, 00002.jpg,...
                save_path = os.path.join(save_class_dir, save_filename)

                # Lưu ảnh đã xử lý
                cv2.imwrite(save_path, img_resized)

                # Ghi ngay đường dẫn ảnh gốc vào file log để nếu chương trình lỗi giữa chừng, lần sau sẽ không xử lý lại
                f_log.write(img_path + "\n")

            except Exception as e:
                print(f"\n❌ Đã xảy ra lỗi khi xử lý ảnh {img_path}: {e}")

    print(f"\n✅ Hoàn tất! Đã xử lý và lưu {len(unprocessed_tasks)} ảnh mới vào thư mục '{save_dir}'.")

# --- CÁCH CHẠY ---
if __name__ == "__main__":
    preprocess_all_new_images(
        source_path="output_images",
        save_dir="preprocess",
        target_size=(224, 224)
    )