
import torch
import torch.nn as nn
import torch.optim as optim

from src.data.cifar10 import get_cifar10_loaders
from src.models.resnet18 import build_resnet18


def main():
    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    train_loader, val_loader, _ = get_cifar10_loaders()

    model = build_resnet18().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=5e-4
    )

    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[50, 75],
        gamma=0.1
    )

    epochs = 100
    best_accuracy = 0.0

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()

        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                total += labels.size(0)
                correct += (predictions == labels).sum().item()

        val_accuracy = 100 * correct / total

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {running_loss/len(train_loader):.4f} | "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                "best_resnet18.pth"
            )

    print("Best validation accuracy:", best_accuracy)


if __name__ == "__main__":
    main()
