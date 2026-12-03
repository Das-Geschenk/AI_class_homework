import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import load_data
from models import EXPERIMENTS, build_model
from report import plot_history, summarize_test, compare_cam


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = correct = count = 0
    predictions = []
    with torch.set_grad_enabled(optimizer is not None):
        for batch, (images, labels) in enumerate(loader, start=1):
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            predicted = logits.detach().argmax(1)
            predictions.append(predicted.cpu())
            loss_sum += loss.item() * len(labels)
            correct += (predicted == labels).sum().item()
            count += len(labels)
            if optimizer is not None and (batch == 1 or batch % 25 == 0 or batch == len(loader)):
                print(f"  batch {batch}/{len(loader)}  loss {loss_sum / count:.4f}", flush=True)
    return loss_sum / count, correct / count, torch.cat(predictions)


def train(name, training, validation, test, args, device):
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model, target_layer = build_model(name, pretrained=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003 if name == "resnet18" else 0.001)
    scheduler = None
    if name in ("improved", "resnet18"):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=2
        )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    history = []
    best_accuracy, best_loss = -1.0, float("inf")
    stale_epochs = 0
    checkpoint = out / "best.pt"
    for epoch in range(1, args.epochs + 1):
        print(f"{name} epoch {epoch}/{args.epochs} starting", flush=True)
        train_loss, train_acc, _ = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc, _ = run_epoch(model, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, lr=lr))
        print(f"{name} {epoch}/{args.epochs}  train {train_acc:.2%}  "
              f"val {val_acc:.2%}  val loss {val_loss:.4f}  lr {lr:.2g}", flush=True)
        if (val_acc, -val_loss) > (best_accuracy, -best_loss):
            best_accuracy, best_loss = val_acc, val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale_epochs += 1
        if scheduler is not None:
            scheduler.step(val_loss)
            if stale_epochs >= args.patience:
                break
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, out)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test_loss, test_acc, predictions = run_epoch(
        model, DataLoader(test, batch_size=args.batch_size), device
    )
    metrics = summarize_test(test, predictions, out)
    metrics.update(test_loss=test_loss, test_accuracy=test_acc,
                   best_epoch=best_epoch, best_val_accuracy=best_accuracy)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"{name} test accuracy: {test_acc:.2%}", flush=True)
    return model, target_layer, predictions, metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate CIFAR-10 classifiers.")
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "results")
    parser.add_argument("--models", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error("epochs, batch size and patience must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    print(f"Device: {device}", flush=True)
    training, validation, test = load_data(args.data, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps({**vars(args), "resolved_device": str(device)}, default=str, indent=2),
        encoding="utf-8",
    )
    cam_models, metrics = {}, {}
    for name in dict.fromkeys(args.models):
        model, layer, predictions, metrics[name] = train(
            name, training, validation, test, args, device
        )
        if name in ("improved", "resnet18"):
            cam_models[name] = (model.cpu(), layer, predictions)
    (args.output / "comparison.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if cam_models:
        compare_cam(test, cam_models, args.output)


if __name__ == "__main__":
    main()
