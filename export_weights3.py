import torch
import torch.nn as nn
import snntorch as snn
import struct

class PlantSNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(3, 8)
        self.lif1 = snn.Leaky(beta=0.9)

        self.fc2 = nn.Linear(8, 2)
        self.lif2 = snn.Leaky(beta=0.9)

model = PlantSNN()

model.load_state_dict(
    torch.load(
        "snn_model.pth",
        map_location="cpu"
    )
)

count = 0

with open("weights.mem", "w") as f:

    for name, param in model.named_parameters():

        values = param.detach().numpy().flatten()

        for value in values:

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

print("Total Parameters =", count)
print("weights.mem generated")