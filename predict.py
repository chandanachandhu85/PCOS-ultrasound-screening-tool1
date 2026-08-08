import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
MODEL_PATH = "pcos_model.h5"
IMAGE_FOLDER = "."   # looks for images in the same folder as this script

# ------------------------------------------------------------------
# LOAD MODEL (loads once, reused every run)
# ------------------------------------------------------------------
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully.\n")

# ------------------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------------------
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    arr = np.array(img) / 255.0
    batch = np.expand_dims(arr, axis=0)

    pred = model.predict(batch, verbose=0)[0][0]
    label = "Notinfected" if pred > 0.5 else "Infected"
    confidence = pred if pred > 0.5 else 1 - pred
    return img, label, confidence

# ------------------------------------------------------------------
# FIND SAMPLE IMAGES AUTOMATICALLY (jpg/png/jpeg/webp in this folder)
# ------------------------------------------------------------------
image_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
    image_paths.extend(glob.glob(os.path.join(IMAGE_FOLDER, ext)))

if not image_paths:
    print("No images found in this folder. Add some .jpg/.png images and run again.")
    exit()

print(f"Found {len(image_paths)} image(s). Running predictions...\n")

# ------------------------------------------------------------------
# DASHBOARD DISPLAY (grid of images + predictions)
# ------------------------------------------------------------------
num_images = len(image_paths)
cols = min(3, num_images)
rows = (num_images + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5.5 * rows))
fig.suptitle("PCOS Ultrasound Screening — Live Prediction Dashboard",
             fontsize=16, fontweight='bold')

# Make axes always iterable as a flat list
if num_images == 1:
    axes = [axes]
else:
    axes = np.array(axes).flatten()

for ax, img_path in zip(axes, image_paths):
    img, label, confidence = predict_image(img_path)
    color = "green" if label == "Notinfected" else "red"

    ax.imshow(img)
    ax.axis("off")
    ax.set_title(f"{os.path.basename(img_path)}\n{label} ({confidence*100:.1f}%)",
                 fontsize=11, color=color, fontweight='bold')

    print(f"{os.path.basename(img_path)} -> {label}  |  Confidence: {confidence*100:.2f}%")

# Hide any unused empty subplot slots
for ax in axes[num_images:]:
    ax.axis("off")

plt.tight_layout()
plt.savefig("dashboard_output.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nDashboard saved as dashboard_output.png")
print("Done. You can re-run this script anytime with the ▶ Run button.")
