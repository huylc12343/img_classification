import yt_dlp
import json

# Danh sách từ khóa và danh mục
categories = {
    "Thuy_loi":"ngành thủy lợi, đề điều",
    "Nong_nghiep":"ngành nông nghiệp, chăn nuôi",
    "Giao_duc":"ngành giáo dục, đào tạo",
    "Y_te":"ngành y tế, chăm sóc sức khỏe",
    "Am_nhac":"ngành âm nhạc, nghệ thuật",
    "Am_thuc":"ngành ẩm thực, nấu ăn",
    "The_thao":"ngành thể thao, vận động",
}


# Lưu kết quả
data = []

# Crawl video cho từng danh mục
for category, keyword in categories.items():
    print(f"Đang tìm kiếm video cho: {category}...")
    
    # Cấu hình yt-dlp để tìm kiếm video trên YouTube
    ydl_opts = {
        "quiet": True,
        "extract_flat": True,
        "force_generic_extractor": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        search_results = ydl.extract_info(f"ytsearch10:{keyword}", download=False)
    
    # Lấy danh sách URL
    video_urls = [entry["url"] for entry in search_results["entries"][:10]]

    # Thêm vào dữ liệu
    data.append({
        "Class": category,
        "URL": video_urls
    })

# Lưu vào file JSON
json_filename = "youtube_links.json"
with open(json_filename, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f"✅ Danh sách link YouTube đã được lưu vào {json_filename}")
