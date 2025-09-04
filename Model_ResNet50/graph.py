import matplotlib.pyplot as plt
import pandas as pd

# Đọc dữ liệu từ file CSV
log_file = 'new_label_ResNet50/history_detailed.csv'  # Thay bằng đường dẫn thật nếu cần
df = pd.read_csv(log_file)

# Tạo chỉ số epoch toàn cục (vd: Batch 2 Epoch 3 → Global Epoch = 13)
df['Global_Epoch'] = (df['Batch'] - 1) * 10 + df['Epoch']

# === 1. VẼ ACCURACY ===
plt.figure(figsize=(10, 6))
plt.plot(df['Global_Epoch'], df['Accuracy'], color='red', label='Training Accuracy')
plt.plot(df['Global_Epoch'], df['Val_Accuracy'], color='blue', label='Validation Accuracy')
plt.title('Training & Validation Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.savefig('accuracy_over_epochs_ResNet.png')
plt.show()

# === 2. VẼ LOSS ===
plt.figure(figsize=(10, 6))
plt.plot(df['Global_Epoch'], df['Loss'], color='orange', label='Training Loss')
plt.plot(df['Global_Epoch'], df['Val_Loss'], color='green', label='Validation Loss')
plt.title('Training & Validation Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True)
plt.tight_layout()
plt.savefig('loss_over_epochs_ResNet.png')
plt.show()
