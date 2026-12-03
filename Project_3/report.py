import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F


def plot_history(history, out):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=split)
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    axes[2].plot(epochs, [row["lr"] for row in history])
    axes[2].set(xlabel="Epoch", title="Learning rate")
    fig.savefig(out / "training.png", dpi=160)
    plt.close(fig)


def summarize_test(test, predictions, out):
    labels = torch.tensor(test.targets)
    size = len(test.classes)
    matrix = torch.bincount(labels * size + predictions, minlength=size**2).reshape(size, size)
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(size), yticks=range(size), xticklabels=test.classes,
           yticklabels=test.classes, xlabel="Predicted class", ylabel="True class")
    ax.tick_params(axis="x", labelrotation=45)
    for row in range(size):
        for col in range(size):
            value = matrix[row, col].item()
            ax.text(col, row, str(value), ha="center", va="center",
                    color="white" if value > matrix.max().item() / 2 else "black")
    fig.colorbar(image, ax=ax)
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)

    # Choose errors from the most frequent off-diagonal entries.
    confusions = matrix.clone()
    confusions.fill_diagonal_(0)
    pairs = confusions.flatten().argsort(descending=True, stable=True)
    examples = []
    for pair in pairs.tolist():
        true, predicted = divmod(pair, size)
        if confusions[true, predicted] == 0 or len(examples) == 6:
            break
        index = torch.where((labels == true) & (predictions == predicted))[0][0].item()
        examples.append(dict(index=index, true=test.classes[true],
                             predicted=test.classes[predicted],
                             pair_count=confusions[true, predicted].item()))
    if examples:
        fig, axes = plt.subplots(1, len(examples), squeeze=False,
                                 figsize=(2.4 * len(examples), 2.8), layout="constrained")
        for ax, example in zip(axes[0], examples):
            ax.imshow(test.data[example["index"]])
            ax.set_title(f'#{example["index"]}\n{example["true"]} → {example["predicted"]}')
            ax.axis("off")
        fig.savefig(out / "errors.png", dpi=160)
        plt.close(fig)
    return dict(
        classes=test.classes, confusion_matrix=matrix.tolist(),
        class_accuracy=dict(zip(test.classes, (matrix.diag() / matrix.sum(1)).tolist())),
        error_examples=examples,
    )


def grad_cam(model, target_layer, image, target):
    activations = []
    handle = target_layer.register_forward_hook(
        lambda module, inputs, output: activations.append(output)
    )
    try:
        model.eval()
        logits = model(image.unsqueeze(0))
        activation = activations[0]
        gradient, = torch.autograd.grad(logits[0, target], activation)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = (weights * activation).sum(dim=1, keepdim=True).relu()
        heatmap = F.interpolate(heatmap, size=image.shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0].detach()
        return heatmap / heatmap.max().clamp_min(1e-12)
    finally:
        handle.remove()


def compare_cam(test, models, out):
    labels = torch.tensor(test.targets)
    correct = torch.stack([pred == labels for _, _, pred in models.values()])
    groups = (correct.all(0), correct.any(0) & ~correct.all(0), ~correct.any(0))
    indices = []
    for group in groups:
        indices.extend(torch.where(group)[0][:2].tolist())
    fig, axes = plt.subplots(len(indices), len(models) + 1, squeeze=False,
                             figsize=(3 * (len(models) + 1), 2.7 * len(indices)),
                             layout="constrained")
    for row, index in zip(axes, indices):
        image, target = test[index]
        original = test.data[index]
        row[0].imshow(original)
        row[0].set_title(f"#{index} · True: {test.classes[target]}")
        for ax, (name, (model, layer, predictions)) in zip(row[1:], models.items()):
            heatmap = grad_cam(model, layer, image, target)
            ax.imshow(original)
            ax.imshow(heatmap, cmap="jet", alpha=(0.55 * heatmap).numpy(), vmin=0, vmax=1)
            ax.set_title(f"{name} · Pred: {test.classes[predictions[index]]}")
        for ax in row:
            ax.axis("off")
    fig.savefig(out / "grad_cam.png", dpi=160)
    plt.close(fig)
