import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ==========================================
# Device
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device =", DEVICE)

# ==========================================
# Parameters
# ==========================================

IMG_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 1

# ==========================================
# Transforms
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# ==========================================
# Dataset
# ==========================================

train_dataset = datasets.ImageFolder(
    root="train",
    transform=transform
)

valid_dataset = datasets.ImageFolder(
    root="valid",
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

NUM_CLASSES = len(train_dataset.classes)

print("Classes =", NUM_CLASSES)
print("Training Images =", len(train_dataset))
print("Validation Images =", len(valid_dataset))

# ==========================================
# CNN Model
# ==========================================

class PlantCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=8,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                16 * 16 * 16,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                NUM_CLASSES
            )
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.fc(x)

        return x


model = PlantCNN().to(DEVICE)

# ==========================================
# Loss + Optimizer
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# ==========================================
# Training
# ==========================================

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{EPOCHS}]"
    )

    print(
        "Loss =",
        running_loss / len(train_loader)
    )

# ==========================================
# Save Model
# ==========================================

torch.save(
    model.state_dict(),
    "plant_model.pth"
)

print("\nModel Saved Successfully!")
