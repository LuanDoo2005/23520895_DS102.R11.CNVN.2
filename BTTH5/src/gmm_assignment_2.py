import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.gmm import GaussianMixtureModel


image_path = "data/sample.jpg"
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"Place an image to segment at {image_path}.")

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
height, width = image_rgb.shape[:2]
max_side = 250
if max(height, width) > max_side:
    scale = max_side / max(height, width)
    image_rgb = cv2.resize(
        image_rgb,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )

height, width = image_rgb.shape[:2]
pixels = image_rgb.reshape(-1, 3).astype(np.float64) / 255.0
model = GaussianMixtureModel(K=3, max_iter=50, tol=1e-3, reg=1e-3, random_state=42)
model.fit(pixels)
label_map = model.predict(pixels).reshape(height, width)

border_labels = np.concatenate(
    (label_map[0], label_map[-1], label_map[:, 0], label_map[:, -1])
)
background_label = np.bincount(border_labels, minlength=2).argmax()
foreground_mask = label_map != background_label
result = image_rgb.copy()
result[~foreground_mask] = 255

os.makedirs("Output_Evidence", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(image_rgb)
axes[0].set_title("Input")
axes[1].imshow(foreground_mask, cmap="gray")
axes[1].set_title("Foreground mask")
axes[2].imshow(result)
axes[2].set_title("Background set to white")
for axis in axes:
    axis.axis("off")
fig.tight_layout()
fig.savefig("Output_Evidence/gmm_ass2_background_removal.png", bbox_inches="tight")
plt.show()