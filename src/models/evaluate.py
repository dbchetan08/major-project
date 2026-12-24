import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from src.data.cifar10 import get_cifar10_loaders
from src.models.resnet18 import build_resnet18


def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    _, _, test_loader = get_cifar10_loaders()

    model = build_resnet18().to(device)

    model.load_state_dict(
        torch.load(
            "best_resnet18.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    print("Accuracy:", accuracy_score(
        all_labels, all_predictions
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        all_labels, all_predictions
    ))

    print("\nClassification Report:")
    print(classification_report(
        all_labels, all_predictions
    ))


if __name__ == "__main__":
    main()