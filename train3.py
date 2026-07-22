import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn
import pandas as pd

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

df = pd.read_csv("rgb_dataset.csv")

X = df[["R", "G", "B"]].values / 255.0
y = df["label"].values

X = torch.tensor(
    X,
    dtype=torch.float32
)

y = torch.tensor(
    y,
    dtype=torch.long
)

dataset = TensorDataset(X, y)

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True
)

class PlantSNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3, 8)
        self.lif1 = snn.Leaky(beta=0.9)

        self.fc2 = nn.Linear(8, 2)
        self.lif2 = snn.Leaky(beta=0.9)

    def forward(self, x):

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        cur1 = self.fc1(x)
        spk1, mem1 = self.lif1(cur1, mem1)

        cur2 = self.fc2(spk1)
        spk2, mem2 = self.lif2(cur2, mem2)

        return mem2

model = PlantSNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

EPOCHS = 10

for epoch in range(EPOCHS):

    total_loss = 0

    for inputs, labels in loader:

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{EPOCHS} Loss = {total_loss/len(loader):.4f}"
    )

torch.save(
    model.state_dict(),
    "snn_model.pth"
)

print("Training Complete")