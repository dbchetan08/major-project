import torch
import torch.nn.functional as F

from src.models.resnet18 import build_resnet18


class Classifier:

    def __init__(self, checkpoint, device=None):

        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.model = build_resnet18().to(self.device)

        state = torch.load(
            checkpoint,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state)
        self.model.eval()

    def predict_batch(self, images):

        images = images.to(self.device)

        with torch.no_grad():
            logits = self.model(images)

            probabilities = F.softmax(
                logits, dim=1
            )

            predicted_classes = probabilities.argmax(
                dim=1
            )

            confidence = probabilities.max(dim=1).values

        return {
            "logits": logits.cpu(),
            "probabilities": probabilities.cpu(),
            "predicted_classes": predicted_classes.cpu(),
            "confidence": confidence.cpu()
        }