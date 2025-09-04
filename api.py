from fastapi import FastAPI, File, UploadFile, Request, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import firebase_admin
from firebase_admin import credentials, storage, firestore
import traceback
import time
import tensorflow as tf
import numpy as np
import cv2
import requests # Import requests library
from collections import Counter

app = FastAPI()

# ------------------------ CORS Middleware ------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------ Load Model ------------------------
MODEL_PATH = "new_label_ResNet50/Model_ResNet50.h5"
LABELS = ["âm nhạc", "ẩm thực", "giáo dục", "nông nghiệp", "thể thao", "thủy lợi", "y tế"]
TARGET_SIZE = (224, 224)
FRAME_STEP = 12

image_model = None
video_model = None

try:
    image_model = tf.keras.models.load_model(MODEL_PATH)
    video_model = image_model
    print("✅ Models loaded.")
except Exception as e:
    print(f"❌ Lỗi khi load model: {e}")

# ------------------------ Firebase Init ------------------------
cred_path = "D:/DATN/testfirestore-e44cf-firebase-adminsdk-d7kif-1b8a6bb0c2.json"
db = None
bucket = None

try:
    if os.path.exists(cred_path):
        cred = credentials.Certificate(cred_path)
        firebase_admin.initialize_app(cred, {
            'storageBucket': 'testfirestore-e44cf.appspot.com'
        })
        db = firestore.client()
        bucket = storage.bucket()
        print("✅ Firebase initialized.")
    else:
        print(f"❌ Không tìm thấy credentials tại: {cred_path}")
except Exception as e:
    print(f"❌ Lỗi Firebase init: {e}")
    print(traceback.format_exc())

# ------------------------ Root ------------------------
@app.get("/")
async def home():
    return {"message": "Welcome to Image/Video Classification API"}

# ------------------------ Predict & Upload ------------------------
@app.post("/predict_and_upload/")
async def predict_and_upload(file: UploadFile = File(...)):
    if not image_model or not video_model:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng")
    if not db or not bucket:
        raise HTTPException(status_code=503, detail="Firebase chưa sẵn sàng.")

    try:
        contents = await file.read()
        ext = os.path.splitext(file.filename)[-1].lower()
        label = "Không xác định"

        # === DỰ ĐOÁN ẢNH ===
        if ext in [".jpg", ".jpeg", ".png", ".webp"]:
            img_np = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            img_resized = cv2.resize(img, TARGET_SIZE)
            input_tensor = np.expand_dims(img_resized, axis=0) / 255.0
            pred = image_model.predict(input_tensor)
            label = LABELS[np.argmax(pred)]

        # === DỰ ĐOÁN VIDEO ===
        elif ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
            temp_video_path = f"temp_predict_{int(time.time())}{ext}" # Add timestamp to avoid conflicts
            with open(temp_video_path, "wb") as f:
                f.write(contents)

            cap = cv2.VideoCapture(temp_video_path)
            preds = []
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % FRAME_STEP == 0:
                    frame_resized = cv2.resize(frame, TARGET_SIZE)
                    input_tensor = np.expand_dims(frame_resized, axis=0) / 255.0
                    pred = video_model.predict(input_tensor)
                    preds.append(LABELS[np.argmax(pred)])
                frame_count += 1
            cap.release()
            os.remove(temp_video_path)
            label = Counter(preds).most_common(1)[0][0] if preds else "Không thể xử lý video"

        else:
            raise HTTPException(status_code=415, detail="Định dạng file không hỗ trợ")

        # === UPLOAD SAU KHI DỰ ĐOÁN XONG ===
        filename = f"{int(time.time())}_{file.filename}"
        blob = bucket.blob(filename)
        blob.upload_from_string(contents, content_type=file.content_type)
        url = blob.generate_signed_url(version="v4", expiration=3600 * 24 * 7)

        file_type = "image" if ext in [".jpg", ".jpeg", ".png", ".webp"] else "video"

        metadata = {
            "Label": label,
            "Name": filename, # This is the unique name in storage
            "OriginalName": file.filename, # This is the original name provided by the user
            "Type": file_type,
            "ImageUrl": url,
            "Timestamp": firestore.SERVER_TIMESTAMP
        }

        _, ref = db.collection("uploads").add(metadata)
        doc = ref.get().to_dict()
        doc["id"] = ref.id

        return {
            "message": "Dự đoán & Upload thành công",
            "prediction": label,
            "metadata_id": ref.id,
            "metadata": doc
        }

    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý file: {e}")

# --- NEW ENDPOINT: Predict on existing media ---
class PredictExistingRequest(BaseModel):
    document_id: str

@app.post("/predict_existing_media/")
async def predict_existing_media(request: PredictExistingRequest):
    if not image_model or not video_model:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng")
    if not db or not bucket:
        raise HTTPException(status_code=503, detail="Firebase chưa sẵn sàng.")

    try:
        doc_ref = db.collection("uploads").document(request.document_id)
        doc = doc_ref.get()
        if not doc.exists:
            raise HTTPException(status_code=404, detail="Không tìm thấy document")

        media_data = doc.to_dict()
        image_url = media_data.get("ImageUrl")
        file_type = media_data.get("Type")
        original_name = media_data.get("OriginalName")
        
        if not image_url or not file_type:
            raise HTTPException(status_code=400, detail="Thiếu thông tin URL hoặc loại file.")

        # Tải xuống nội dung file
        response = requests.get(image_url)
        response.raise_for_status()
        contents = response.content

        label = "Không xác định"

        if file_type == "image":
            img_np = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(status_code=422, detail="Không thể giải mã ảnh")
            img_resized = cv2.resize(img, TARGET_SIZE)
            input_tensor = np.expand_dims(img_resized, axis=0) / 255.0
            pred = image_model.predict(input_tensor)
            label = LABELS[np.argmax(pred)]

        elif file_type == "video":
            temp_video_path = f"temp_predict_existing_{int(time.time())}.mp4"
            with open(temp_video_path, "wb") as f:
                f.write(contents)

            cap = cv2.VideoCapture(temp_video_path)
            preds = []
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % FRAME_STEP == 0:
                    frame_resized = cv2.resize(frame, TARGET_SIZE)
                    input_tensor = np.expand_dims(frame_resized, axis=0) / 255.0
                    pred = video_model.predict(input_tensor)
                    preds.append(LABELS[np.argmax(pred)])
                frame_count += 1
            cap.release()
            os.remove(temp_video_path)
            label = Counter(preds).most_common(1)[0][0] if preds else "Không thể xử lý video"

        else:
            raise HTTPException(status_code=415, detail=f"Loại file không hỗ trợ: {file_type}")

        # Cập nhật lại nhãn vào Firestore
        doc_ref.update({"Label": label})

        return {
            "message": f"Dự đoán lại thành công cho '{original_name}'",
            "prediction": label,
            "document_id": request.document_id
        }

    except requests.exceptions.RequestException as req_e:
        print(f"Lỗi khi tải file từ Firebase Storage: {req_e}")
        raise HTTPException(status_code=500, detail=f"Không thể tải file: {req_e}")
    except Exception as e:
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý dự đoán: {e}")

# ------------------------ List Uploads ------------------------
@app.get("/list_uploads/")
async def list_uploads():
    if not db:
        raise HTTPException(status_code=503, detail="Firestore chưa kết nối.")
    try:
        docs = db.collection("uploads").order_by("Timestamp", direction=firestore.Query.DESCENDING).stream()
        return {"uploads": [{**d.to_dict(), "id": d.id} for d in docs]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi: {e}")

# ------------------------ Update Metadata ------------------------
class UpdateMetadataRequest(BaseModel):
    document_id: str
    new_name: str
    new_label: str

@app.post("/update_metadata/")
async def update_metadata(data: UpdateMetadataRequest):
    if not db:
        raise HTTPException(status_code=503, detail="Firestore chưa kết nối.")
    try:
        ref = db.collection("uploads").document(data.document_id)
        if not ref.get().exists:
            raise HTTPException(status_code=404, detail="Không tìm thấy document")
        
        # We need to update the OriginalName, not the Name (which is unique in storage)
        ref.update({
            "OriginalName": data.new_name, 
            "Label": data.new_label
        })
        return {"message": "Cập nhật thành công"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ------------------------ Delete Media ------------------------
@app.delete("/delete_media/{document_id}")
async def delete_media(document_id: str):
    if not db or not bucket:
        raise HTTPException(status_code=503, detail="Firebase chưa sẵn sàng.")
    try:
        ref = db.collection("uploads").document(document_id)
        doc = ref.get()
        if not doc.exists:
            raise HTTPException(status_code=404, detail="Không tìm thấy document")
        data = doc.to_dict()
        filename_in_storage = data.get("Name") # Use 'Name' as it's the unique ID in storage
        if filename_in_storage:
            blob = bucket.blob(filename_in_storage)
            if blob.exists():
                blob.delete()
        ref.delete()
        return {"message": "Đã xóa thành công"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ------------------------ Run Server ------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)