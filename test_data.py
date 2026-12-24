from src.data.cifar10 import get_cifar10_loaders

train_loader, val_loader, test_loader = (
    get_cifar10_loaders()
)

images, labels = next(iter(train_loader))

print("Images:", images.shape)
print("Labels:", labels.shape)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))