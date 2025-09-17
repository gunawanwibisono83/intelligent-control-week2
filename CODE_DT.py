import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# =======================
# 1. Load Dataset
# =======================
color_data = pd.read_csv('colors_augmented.csv')   # pastikan nama file sesuai

X = color_data[['R', 'G', 'B']].values
y = color_data['ColorName'].values

# Encode label
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# =======================
# 2. Model Decision Tree
# =======================
# Model Decision Tree dengan depth lebih besar
model = DecisionTreeClassifier(max_depth=20, random_state=42)
model.fit(X_train, y_train)

print("Akurasi uji Decision Tree:", accuracy_score(y_test, model.predict(X_test)))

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

# Buat hanya area deteksi kiri & kanan
def get_rois(frame):
    height, width, _ = frame.shape
    box_size = 80
    positions = [-200, 200]  # hanya kiri dan kanan
    rois = []

    for offset_x in positions:
        x1 = width // 2 - box_size // 2 + offset_x
        y1 = height // 2 - box_size // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        rois.append(((x1, y1, x2, y2), frame[y1:y2, x1:x2]))

    return rois

while True:
    ret, frame = cap.read()
    if not ret:
        break

    colors_detected_frame = []

    for (x1, y1, x2, y2), roi in get_rois(frame):
        avg_color = np.mean(roi, axis=(0, 1)).astype(int)  # (B,G,R)
        avg_color_rgb = avg_color[::-1]  # ke (R,G,B)

        # Prediksi dengan DT
        color_pred_idx = model.predict([avg_color_rgb])[0]
        color_pred = label_encoder.inverse_transform([color_pred_idx])[0]

        # Cari warna asli (nearest dari dataset)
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
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
        cv2.putText(frame, color_pred, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.circle(frame, (x1 + 40, y2 + 40), 30, tuple(int(c) for c in avg_color), -1)

        colors_detected_frame.append((color_pred, true_color, int(color_accuracy)))

    # Tampilkan akurasi global
    cv2.putText(frame, f"Akurasi: {int(color_accuracy)}%", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Color Detection (Decision Tree)", frame)

    # =======================
    # Log di terminal
    # =======================
    for det, true_c, acc in colors_detected_frame:
        print(f"Deteksi: {det:<15} | Asli: {true_c:<15} | Akurasi: {acc}%")

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
