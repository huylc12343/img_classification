import os
import cv2
import numpy as np
from tqdm import tqdm

# --- Hàm lưu hình ---
def save_image(image, output_path, frame_index):
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    cv2.imwrite(os.path.join(output_path, f"frame_{frame_index}.jpg"), image)
    print(f"💾 Image saved at frame {frame_index}")

# --- Hàm tính histogram RGB ---
def get_rgb_histogram(image):
    chans = cv2.split(image)  # Tách thành B, G, R
    hist = []
    for chan in chans:
        h = cv2.calcHist([chan], [0], None, [256], [0, 256])
        h = cv2.normalize(h, h).flatten()
        hist.extend(h)
    return np.array(hist)

# --- Hàm phát hiện chuyển cảnh ---
def get_many_scene(video_path, output_path, threshold=0.5):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    ret, prev_frame = cap.read()
    if not ret:
        print("❌ Cannot read video.")
        return

    prev_hist = get_rgb_histogram(prev_frame)
    frame_index = 0
    scene_index = 0

    with tqdm(total=total_frames, desc=f"🛠️ Đang xử lý {os.path.basename(video_path)}", unit="frame") as pbar:
        while ret:
            ret, curr_frame = cap.read()
            if not ret:
                break

            curr_hist = get_rgb_histogram(curr_frame)
            diff = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL)

            if diff < threshold:
                scene_index += 1
                save_image(curr_frame, output_path, frame_index)
                print(f"⚡ Scene Change at frame {frame_index}, correlation: {diff:.4f}")

            prev_hist = curr_hist
            frame_index += 1
            pbar.update(1)

    cap.release()
    cv2.destroyAllWindows()

# --- Hàm duyệt toàn bộ thư mục ---
def open_folder(root_path):
    print(f"🔹 Đang mở thư mục gốc: {root_path}")
    os.makedirs("output_images", exist_ok=True)

    for dirpath, dirnames, filenames in os.walk(root_path):
        for file in filenames:
            if not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):  # Chỉ xử lý file video
                continue

            video_path = os.path.join(dirpath, file)

            # Tạo đường dẫn tương ứng trong output_images
            relative_path = os.path.relpath(video_path, root_path)
            output_video_path = os.path.splitext(os.path.join("output_images", relative_path))[0]

            if os.path.exists(output_video_path):
                print(f"⏩ Đã xử lý, bỏ qua: {video_path}")
                continue

            print(f"🎥 Đang xử lý video: {video_path}")
            try:
                os.makedirs(output_video_path, exist_ok=True)
                get_many_scene(video_path, output_video_path, threshold=0.9)
                print(f"✅ Xử lý xong: {video_path}")
            except Exception as e:
                print(f"⚠️ Lỗi khi xử lý {video_path}: {e}")

    print("🏁 Hoàn thành toàn bộ!")


# --- Chạy ---
open_folder("videos")
