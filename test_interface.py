import torch

from src.models.predict import Classifier

classifier = Classifier("best_resnet18.pth")

images = torch.randn(8, 3, 32, 32)

results = classifier.predict_batch(images)

print(results["predicted_classes"])
print(results["probabilities"].shape)
print(results["confidence"].shape)