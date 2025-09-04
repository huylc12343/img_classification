import matplotlib.pyplot as plt
import pandas as pd

# Đọc dữ liệu từ file CSV
log_file = 'new_label_ResNet50/history_detailed.csv'  # Thay bằng đường dẫn thật nếu cần
df = pd.read_csv(log_file)

# Tạo chỉ số epoch toàn cục (vd: Batch 2 Epoch 3 → Global Epoch = 13)
df['Global_Epoch'] = (df['Batch'] - 1) * 10 + df['Epoch']

# Thêm smoothing (rolling average)
window_size = 20  # Tùy chỉnh mức độ mượt mong muốn
df['Accuracy_smooth'] = df['Accuracy'].rolling(window=window_size).mean()
df['Val_Accuracy_smooth'] = df['Val_Accuracy'].rolling(window=window_size).mean()
df['Loss_smooth'] = df['Loss'].rolling(window=window_size).mean()
df['Val_Loss_smooth'] = df['Val_Loss'].rolling(window=window_size).mean()

# === 1. VẼ ACCURACY ===
plt.figure(figsize=(10, 6))
plt.plot(df['Global_Epoch'], df['Accuracy_smooth'], color='red', label='Training Accuracy (Smoothed)')
plt.plot(df['Global_Epoch'], df['Val_Accuracy_smooth'], color='blue', label='Validation Accuracy (Smoothed)')
plt.title('Smoothed Training & Validation Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.savefig('accuracy_smoothed_over_epochs_ResNet.png')
plt.show()

# === 2. VẼ LOSS ===
plt.figure(figsize=(10, 6))
plt.plot(df['Global_Epoch'], df['Loss_smooth'], color='orange', label='Training Loss (Smoothed)')
plt.plot(df['Global_Epoch'], df['Val_Loss_smooth'], color='green', label='Validation Loss (Smoothed)')
plt.title('Smoothed Training & Validation Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True)
plt.tight_layout()
plt.savefig('loss_smoothed_over_epochs_ResNet.png')
plt.show()
