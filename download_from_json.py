import os
import json
import yt_dlp
from datetime import datetime

def download_video(url, output_dir, class_name):
    """Tải video từ YouTube và lưu vào thư mục với tên class + thời gian tải"""
    os.makedirs(output_dir, exist_ok=True)  # Tạo thư mục nếu chưa có
    
    # Lấy thời gian hiện tại để đặt tên file
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_filename = f"{class_name}_{timestamp}.%(ext)s"

    # Cấu hình yt-dlp
    ydl_opts = {
        'outtmpl': os.path.join(output_dir, output_filename),
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/mp4',
        'quiet': False  # Hiển thị tiến trình tải
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"✅ Đã tải xong: {url}")
    except Exception as e:
        print(f"⚠️ Lỗi khi tải {url}: {e}")

def download_videos_from_json(json_path, base_output_dir):
    """Đọc file JSON, tải video và lưu vào thư mục tương ứng"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for category in data:
        class_name = category["Class"]
        urls = category["URL"]
        
        # Thư mục lưu video theo danh mục
        class_dir = os.path.join(base_output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        print(f"\n🔹 Đang tải video cho danh mục: {class_name}...\n")

        for url in urls:
            download_video(url, class_dir, class_name)

    print("\n✅ Hoàn thành tải video!")

if __name__ == "__main__":
    json_file = "youtube_links.json"  # File JSON chứa danh sách video
    output_path = "videos"  # Đường dẫn lưu video
    download_videos_from_json(json_file, output_path)
