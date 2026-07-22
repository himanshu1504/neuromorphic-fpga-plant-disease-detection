import torch
import torch.nn as nn
import struct

NUM_CLASSES = 38

class FPGA_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3,8,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1,1))
        )

        self.classifier = nn.Linear(
            16,
            NUM_CLASSES
        )

    def forward(self,x):
        x = self.features(x)
        x = torch.flatten(x,1)
        x = self.classifier(x)
        return x


model = FPGA_CNN()

model.load_state_dict(
    torch.load(
        "fpga_model.pth",
        map_location="cpu"
    )
)

count = 0

with open("fpga_weights.mem","w") as f:

    for name,param in model.named_parameters():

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

            count += 1

print("Total Weights =", count)
print("fpga_weights.mem generated")
