import torch
from src.models.resnet18 import build_resnet18

model = build_resnet18()

dummy_input = torch.randn(4, 3, 32, 32)

output = model(dummy_input)

print("Output shape:", output.shape)