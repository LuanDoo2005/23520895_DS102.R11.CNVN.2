import os
import cv2
import numpy as np

def load_xray_subset(base_dir, samples_per_class=200, img_size=512, seed=42):
    np.random.seed(seed)
    images = []
    labels = []
    class_map = {
        "NORMAL": -1,
        "PNEUMONIA": 1
    }

    for folder_name in class_map:
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            continue
        all_files = sorted(os.listdir(folder_path))
        valid_files = []
        for f in all_files:
            if f.lower().endswith((".jpeg", ".jpg", ".png")):
                valid_files.append(f)

        chosen_files = np.random.choice(valid_files, size=samples_per_class, replace=False)
        label_val = class_map[folder_name]

        for filename in chosen_files:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img_resized = cv2.resize(img, (img_size, img_size))
            img_flat = img_resized.reshape(-1) / 255.0
            images.append(img_flat)
            labels.append(label_val)

    X = np.array(images, dtype=np.float64)
    a = np.array(labels, dtype=np.int64)

    perm = np.random.permutation(len(X))
    X = X[perm]
    a = a[perm]
    return X, a

if __name__ == "__main__":
    train_dir = "data/chest_xray/train"
    if not os.path.exists(train_dir):
        train_dir = os.path.join(os.path.dirname(__file__), "../data/chest_xray/train")

    if os.path.exists(train_dir):
        X_sample, a_sample = load_xray_subset(train_dir, samples_per_class=10, img_size=512)
        print("X shape:", X_sample.shape)
        print("a shape:", a_sample.shape)
        print("Labels:", a_sample)
    else:
        print("Dataset folder not found:", train_dir)
