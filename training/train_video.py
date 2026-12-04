from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


class TemperatureScaler(nn.Module):
    """Temperature scaling for confidence calibration (Guo et al., 2017)."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05)


def fit_temperature_scaling(model, val_loader, device, fake_idx, max_iter=100, lr=0.01):
    """Fit temperature scaling on validation logits."""
    model.eval()
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            logits_list.append(logits)
            labels_list.append(y)
    logits = torch.cat(logits_list).to(device)
    labels = torch.cat(labels_list).to(device)

    scaler = TemperatureScaler().to(device)
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=lr, max_iter=max_iter)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaler.temperature.item()


def compute_ece(probs, labels, n_bins=15):
    """Expected Calibration Error."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = labels[mask].mean()
        bin_conf = probs[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return ece


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=Path("training/checkpoints"))
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--mixup-alpha", type=float, default=0.2)
    p.add_argument("--cutmix-alpha", type=float, default=0.0)
    p.add_argument("--cosine-epochs", type=int, default=0, help="Cosine annealing epochs (0=ReduceLROnPlateau)")
    return p.parse_args()


def build_model():
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model, weights.transforms()


def mixup_data(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def main():
    cfg = args()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    metadata_path = cfg.data_dir / 'preprocessing.json'
    preprocessing = json.loads(metadata_path.read_text()) if metadata_path.exists() else {'type': 'full_frame'}
    manifest_path = cfg.data_dir / 'manifest.csv'
    manifest = {}
    source_splits = {}
    if manifest_path.exists():
        with manifest_path.open(newline='') as f:
            for row in csv.DictReader(f):
                for source in row['source_ids'].split(';'):
                    if source_splits.setdefault(source, row['split']) != row['split']:
                        raise ValueError('Source leakage in manifest')
                manifest[row['frame']] = row
    if preprocessing['type'] == 'yunet_aligned_224' and not manifest:
        raise ValueError('Aligned dataset requires manifest')
    model, eval_transform = build_model()
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=eval_transform.mean, std=eval_transform.std),
    ])

    train_ds = datasets.ImageFolder(cfg.data_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(cfg.data_dir / "val", transform=eval_transform)
    test_ds = datasets.ImageFolder(cfg.data_dir / "test", transform=eval_transform)

    if manifest:
        for ds in (train_ds, val_ds, test_ds):
            for path, _ in ds.samples:
                if Path(path).relative_to(cfg.data_dir).as_posix() not in manifest:
                    raise ValueError(f'Untracked frame: {path}')
    if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != test_ds.class_to_idx:
        raise RuntimeError("train/val/test class folders do not match")
    if "fake" not in train_ds.class_to_idx:
        raise RuntimeError(f"Expected a 'fake' class folder, found {sorted(train_ds.class_to_idx)}")
    fake_idx = train_ds.class_to_idx["fake"]

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, pin_memory=True)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    if cfg.cosine_epochs > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.cosine_epochs)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1, factor=0.5)

    best_f1 = -1.0
    stale_epochs = 0
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    history = []

    def evaluate(loader, temp=1.0):
        model.eval()
        ys, preds, probs, logits_all = [], [], [], []
        total_loss = 0.0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits = model(x) / temp
                total_loss += criterion(logits, y).item() * y.size(0)
                p = torch.softmax(logits, dim=1)[:, fake_idx]
                ys.extend(y.cpu().numpy().tolist())
                preds.extend(logits.argmax(1).cpu().numpy().tolist())
                probs.extend(p.cpu().numpy().tolist())
                logits_all.append(logits.cpu())
        y_true = np.array(ys) == fake_idx
        y_pred = np.array(preds) == fake_idx
        probs_arr = np.array(probs)
        metrics = {
            "loss": total_loss / max(1, len(loader.dataset)),
            "accuracy": accuracy_score(ys, preds),
            "precision_fake": precision_score(y_true, y_pred, zero_division=0),
            "recall_fake": recall_score(y_true, y_pred, zero_division=0),
            "f1_fake": f1_score(y_true, y_pred, zero_division=0),
            "f1_macro": f1_score(ys, preds, average="macro", zero_division=0),
            "recall_real": recall_score(~y_true, ~y_pred, zero_division=0),
            "roc_auc_fake": roc_auc_score(y_true, probs_arr) if len(set(ys)) == 2 else None,
            "brier": brier_score_loss(y_true, probs_arr) if len(set(ys)) == 2 else None,
            "ece": compute_ece(probs_arr, y_true),
        }
        return metrics, np.array(ys), np.array(preds), probs_arr, torch.cat(logits_all) if logits_all else torch.empty(0)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            if cfg.mixup_alpha > 0:
                x, y_a, y_b, lam = mixup_data(x, y, cfg.mixup_alpha)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = model(x)
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = model(x)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * y.size(0)

        val_metrics, _, _, _, val_logits = evaluate(val_loader)
        row = {"epoch": epoch, "train_loss": running / max(1, len(train_loader.dataset)), **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(row)

        if cfg.cosine_epochs > 0:
            scheduler.step()
        else:
            scheduler.step(val_metrics["f1_macro"])

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            stale_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "preprocessing": preprocessing,
                "class_to_idx": train_ds.class_to_idx,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }, cfg.output_dir / "unmaskd_video_best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    # Load best and fit temperature scaling on validation
    checkpoint = torch.load(cfg.output_dir / "unmaskd_video_best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    temperature = fit_temperature_scaling(model, val_loader, device, fake_idx)
    checkpoint["calibration"] = {
        "temperature": float(temperature),
        "method": "temperature_scaling",
    }
    torch.save(checkpoint, cfg.output_dir / "unmaskd_video_best.pt")

    # Evaluate with calibrated temperature
    test_metrics, y_true, y_pred, y_prob, _ = evaluate(test_loader, temp=temperature)
    print("TEST", test_metrics)
    video_metrics = None
    if manifest:
        grouped = defaultdict(list)
        for (path, _), label, prob in zip(test_ds.samples, y_true, y_prob):
            row = manifest[Path(path).relative_to(cfg.data_dir).as_posix()]
            grouped[row["video"]].append((int(label == fake_idx), float(prob)))
        labels = [v[0][0] for v in grouped.values()]
        scores = [float(np.mean([p for _, p in v])) for v in grouped.values()]
        predicted = [p >= .5 for p in scores]
        video_metrics = {"count": len(labels), "accuracy": accuracy_score(labels, predicted), "f1_macro": f1_score(labels, predicted, average="macro", zero_division=0), "recall_fake": recall_score(labels, predicted, zero_division=0), "roc_auc_fake": roc_auc_score(labels, scores) if len(set(labels)) == 2 else None}

    report = classification_report(y_true, y_pred, target_names=[k for k, _ in sorted(train_ds.class_to_idx.items(), key=lambda x: x[1])], digits=4)
    (cfg.output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)

    calibration = {
        "temperature": temperature,
        "method": "temperature_scaling",
    }

    with open(cfg.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "preprocessing": preprocessing,
            "calibration": calibration,
            "video_test": video_metrics,
            "evaluation_unit": "frame",
            "positive_class": "fake",
            "seed": cfg.seed,
            "history": history,
            "test": test_metrics,
            "class_to_idx": train_ds.class_to_idx,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }, f, indent=2)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(cm)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Unmaskd video detector confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Reliability diagram
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability diagram (test)")
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    y_true_bin = np.array(y_true)
    probs = np.array(y_prob)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() > 0:
            ax.plot(probs[mask].mean(), y_true_bin[mask].mean(), 'o', color='tab:blue')
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "reliability_diagram.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()