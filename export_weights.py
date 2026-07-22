import torch
import struct

# CNN architecture same as train.py

import torch.nn as nn

class PlantCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3,8,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*16*16,128),
            nn.ReLU(),
            nn.Linear(128,38)
        )

    def forward(self,x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = PlantCNN()

model.load_state_dict(
    torch.load(
        "plant_model.pth",
        map_location="cpu"
    )
)

with open("weights.mem","w") as f:

    for name,param in model.named_parameters():

        print("Exporting:",name)

        data = param.detach().numpy().flatten()

        for value in data:

            ieee = struct.unpack(
                '>I',
                struct.pack(
                    '>f',
                    float(value)
                )
            )[0]

            f.write(
                f"{ieee:08X}\n"
            )

print("weights.mem generated")
