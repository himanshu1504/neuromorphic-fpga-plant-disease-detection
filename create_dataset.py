import cv2
import os
import pandas as pd
import random

ROOT = "train"

HEALTHY = [
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___healthy",
    "Tomato___healthy"
]

data = []

for folder in os.listdir(ROOT):

    path = os.path.join(ROOT, folder)

    if not os.path.isdir(path):
        continue

    label = 0 if "healthy" in folder.lower() else 1

    files = os.listdir(path)

    for file in files:

        img_path = os.path.join(path, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        h, w, _ = img.shape

        # only 5 samples per image
        for _ in range(5):

            x = random.randint(0, h - 1)
            y = random.randint(0, w - 1)

            R = img[x, y, 0]
            G = img[x, y, 1]
            B = img[x, y, 2]

            data.append([R, G, B, label])

df = pd.DataFrame(
    data,
    columns=["R", "G", "B", "label"]
)

df.to_csv(
    "rgb_dataset.csv",
    index=False
)

print("Dataset Created")
print("Samples =", len(df))