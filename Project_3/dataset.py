import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def load_data(root, seed):
    normalize = transforms.Normalize(
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    )
    training = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    evaluation = transforms.Compose([transforms.ToTensor(), normalize])
    original = datasets.CIFAR10(root, train=True, download=True, transform=training)
    clean = datasets.CIFAR10(root, train=True, transform=evaluation)
    test = datasets.CIFAR10(root, train=False, transform=evaluation)
    indices = torch.randperm(len(original), generator=torch.Generator().manual_seed(seed))
    return Subset(original, indices[5000:].tolist()), Subset(clean, indices[:5000].tolist()), test
