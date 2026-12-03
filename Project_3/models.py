from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class CIFARCNN(nn.Module):
    def __init__(self, improved):
        super().__init__()
        blocks = []
        in_channels = 3
        for channels in (32, 64, 128):
            for _ in range(2 if improved else 1):
                blocks.append(nn.Conv2d(in_channels, channels, 3, padding=1))
                if improved:
                    blocks.append(nn.BatchNorm2d(channels))
                blocks.append(nn.ReLU())
                in_channels = channels
            blocks.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.3 if improved else 0), nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


EXPERIMENTS = ("baseline", "improved_fixed", "improved", "resnet18")


def build_model(name, pretrained=False):
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        # Preserve the pretrained kernels and retain spatial detail on 32px images.
        model.conv1.stride = (1, 1)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model, model.layer4[-1]
    model = CIFARCNN(improved=name != "baseline")
    return model, model.features[-2]
