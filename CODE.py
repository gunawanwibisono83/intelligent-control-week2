import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# =======================
# 1. Load Dataset
# =======================
color_data = pd.read_csv('colors_250.csv')

X = color_data[['R', 'G', 'B']].values
y = color_data['ColorName'].values

# Encode label
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Normalisasi
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# =======================
# 2. Train Model KNN
# =======================
knn = KNeighborsClassifier(n_neighbors=3, weights="distance")
knn.fit(X_train, y_train)

# =======================
# 3. Kamera
# =======================
cap = cv2.VideoCapture(0)

detected_colors = []
true_labels = []

def find_nearest_color(rgb_color):
    distances = np.sqrt(np.sum((X - rgb_color) ** 2, axis=1))
    nearest_index = np.argmin(distances)
    return y[nearest_index]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    box_size = 100
    offset_x = 150  # geser ke kanan sejauh 150 pixel
    x1 = width // 2 - box_size // 2 + offset_x
    y1 = height // 2 - box_size // 2
    x2 = x1 + box_size
    y2 = y1 + box_size

    roi = frame[y1:y2, x1:x2]
    avg_color = np.mean(roi, axis=(0, 1)).astype(int)  # (B, G, R)
    avg_color_rgb = avg_color[::-1]  # ke (R, G, B)

    avg_color_scaled = scaler.transform([avg_color_rgb])
    color_pred_idx = knn.predict(avg_color_scaled)[0]
    color_pred = label_encoder.inverse_transform([color_pred_idx])[0]
    true_color = find_nearest_color(avg_color_rgb)

    detected_colors.append(color_pred)
    true_labels.append(true_color)

    if len(detected_colors) > 50:
        detected_colors.pop(0)
        true_labels.pop(0)

    color_accuracy = (
        accuracy_score(true_labels, detected_colors) * 100 if detected_colors else 0.0
    )

    # =======================
    # Tampilan di kamera
    # =======================
    # Bounding box area sampling
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)

    # Nama warna terdeteksi
    cv2.putText(frame, f"Warna: {color_pred}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # Lingkaran preview warna
    circle_center = (120, 120)
    circle_radius = 40
    cv2.circle(frame, circle_center, circle_radius, tuple(int(c) for c in avg_color), -1)

    # Akurasi realtime (% tanpa desimal)
    cv2.putText(frame, f"Akurasi: {int(color_accuracy)}%", (50, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Color Detection", frame)

    # =======================
    # Log di terminal
    # =======================
    print(f"Deteksi: {color_pred:<15} | Asli: {true_color:<15} | Akurasi: {int(color_accuracy)}%")

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
