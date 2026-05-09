import os
import time
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import timm
import numpy as np
from tqdm import tqdm

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    roc_curve,
    auc
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt

# ==================== CONFIG ==================== #
# Set this to the folder that directly contains 1,2,3,...,A,B,...,Z
DATA_DIR = r"Indian"   # relative path to dataset inside project folder

MODEL_NAME = "swin_tiny_patch4_window7_224"
IMG_SIZE = 224
BATCH_SIZE = 8          # reduce if you get "out of memory"
NUM_EPOCHS = 15          # increased from 1 for proper generalization
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0          # 0 if workers give trouble on Windows
OUTPUT_DIR = "./isl_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==================== DATASETS & AUTO SPLIT ==================== #
def get_data_loaders(data_dir: str, img_size: int, batch_size: int, num_workers: int):
    # Enhanced train transforms with stronger augmentation for better generalization
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),  # resize slightly larger
        transforms.RandomCrop((img_size, img_size)),         # then random crop
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomAffine(
            degrees=15,
            translate=(0.1, 0.1),
            scale=(0.85, 1.15),
            shear=10
        ),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # cutout-style augmentation
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    # One dataset just to know total size & class names (no transform)
    base_dataset = datasets.ImageFolder(data_dir)
    class_names = base_dataset.classes
    print("Classes:", class_names)
    num_total = len(base_dataset)
    print("Total images:", num_total)

    # Fix Data Leakage: Class-wise Sequential Split
    from collections import defaultdict
    import random
    
    class_to_indices = defaultdict(list)
    for idx, (path, class_idx) in enumerate(base_dataset.samples):
        basename = os.path.basename(path)
        name_no_ext = os.path.splitext(basename)[0]
        try:
            num = int(name_no_ext)
        except ValueError:
            num = name_no_ext
        class_to_indices[class_idx].append((num, idx))

    train_idx = []
    val_idx = []
    test_idx = []

    for class_idx in range(len(class_names)):
        items = class_to_indices[class_idx]
        # Sort numerically, but handle mixed types (ints and strings) without throwing TypeError
        items.sort(key=lambda x: (isinstance(x[0], str), x[0]))
        
        n_items = len(items)
        n_tr = int(0.7 * n_items)
        n_va = int(0.15 * n_items)
        
        train_idx.extend([item[1] for item in items[:n_tr]])
        val_idx.extend([item[1] for item in items[n_tr:n_tr + n_va]])
        test_idx.extend([item[1] for item in items[n_tr + n_va:]])

    random.seed(42)
    random.shuffle(train_idx)  # Mix batches for training

    print(f"Split sizes -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Separate datasets with different transforms, same underlying files
    ds_train_full = datasets.ImageFolder(data_dir, transform=train_transform)
    ds_eval_full = datasets.ImageFolder(data_dir, transform=eval_transform)

    train_dataset = Subset(ds_train_full, train_idx)
    val_dataset = Subset(ds_eval_full, val_idx)
    test_dataset = Subset(ds_eval_full, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, class_names

# ==================== MODEL ==================== #
def get_model(model_name: str, num_classes: int):
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    return model.to(device)

# ==================== TRAINING LOOP ==================== #
def train_one_epoch(model, loader, criterion, optimizer, epoch: int):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    loop = tqdm(loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        all_labels.extend(labels.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    return epoch_loss, acc, prec, rec, f1

def evaluate_basic(model, loader, criterion, mode="Val"):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        loop = tqdm(loader, desc=f"[{mode}]", leave=False)
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)
            all_labels.extend(labels.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    return epoch_loss, acc, prec, rec, f1

# ==================== TRAINING WRAPPER ==================== #
def train_model(model, train_loader, val_loader, num_epochs: int, lr: float, weight_decay: float):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Cosine annealing learning rate scheduler for smooth decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    best_val_f1 = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, "best_model.pth")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        start = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Epoch {epoch+1}/{num_epochs}  (LR: {current_lr:.2e}) ---")

        train_loss, train_acc, train_prec, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch
        )

        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate_basic(
            model, val_loader, criterion, mode="Val"
        )

        # Step the scheduler after each epoch
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start
        print(f"Epoch [{epoch+1}/{num_epochs}] - Time: {elapsed:.1f}s")
        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | "
              f"P: {train_prec:.4f} | R: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | "
              f"P: {val_prec:.4f} | R: {val_rec:.4f} | F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"✅ Saved best model (Val F1 = {best_val_f1:.4f})")

    print("Training complete. Best Val F1:", best_val_f1)
    plot_training_history(history, os.path.join(OUTPUT_DIR, "training_history.png"))
    print(f"Saved: training_history.png in {OUTPUT_DIR}")
    
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    return model

# ==================== ADVANCED EVALUATION (TEST) ==================== #
def evaluate_with_metrics_and_plots(model, loader, class_names: List[str]):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_logits = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="[Test Eval]", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)  # logits
            probs = torch.softmax(outputs, dim=1)

            preds = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(outputs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_logits = np.array(all_logits)

    acc = accuracy_score(all_labels, all_preds)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )

    print("\n===== Test Metrics =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"Weighted Precision: {prec_w:.4f}")
    print(f"Weighted Recall:    {rec_w:.4f}")
    print(f"Weighted F1:        {f1_w:.4f}")

    report = classification_report(
        all_labels, all_preds, target_names=class_names, zero_division=0
    )
    print("\nClassification Report:\n", report)

    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, class_names, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_tsne(all_logits, all_labels, class_names, os.path.join(OUTPUT_DIR, "tsne.png"))
    plot_roc_curves(all_labels, all_probs, class_names,
                    os.path.join(OUTPUT_DIR, "roc_curves.png"))

    print(f"\nSaved: classification_report.txt, confusion_matrix.png, tsne.png, roc_curves.png "
          f"in {OUTPUT_DIR}")

# ==================== PLOTTING FUNCTIONS ==================== #
def plot_training_history(history: dict, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    
    ax1.plot(epochs, history["train_loss"], 'b-', label='Training Loss')
    ax1.plot(epochs, history["val_loss"], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    ax2.plot(epochs, history["train_acc"], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history["val_acc"], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: str):
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")

    # Removed text annotations to keep 35-class grid clean and readable
    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_tsne(logits: np.ndarray, labels: np.ndarray,
              class_names: List[str], save_path: str,
              max_samples_per_class: int = 100):
    X = []
    y = []
    for cls_idx in range(len(class_names)):
        cls_mask = (labels == cls_idx)
        cls_indices = np.where(cls_mask)[0]
        if len(cls_indices) == 0:
            continue
        if len(cls_indices) > max_samples_per_class:
            cls_indices = np.random.choice(cls_indices, max_samples_per_class, replace=False)
        X.append(logits[cls_indices])
        y.append(labels[cls_indices])

    X = np.vstack(X)
    y = np.concatenate(y)

    perplexity = min(30, len(X) - 1) if len(X) > 1 else 1
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="random")
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 8))
    for cls_idx, cls_name in enumerate(class_names):
        mask = (y == cls_idx)
        if not np.any(mask):
            continue
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], alpha=0.7, label=cls_name, s=10)

    ax.set_title("t-SNE of Logits (Feature Space)")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    # Legend moved completely outside to right side, split into 2 columns
    ax.legend(markerscale=2, fontsize=8, bbox_to_anchor=(1.04, 0.5), loc='center left', ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_roc_curves(labels: np.ndarray, probs: np.ndarray,
                    class_names: List[str], save_path: str):
    n_classes = len(class_names)

    labels_bin = label_binarize(labels, classes=list(range(n_classes)))
    if labels_bin.shape[1] == 1:
        print("ROC not available: only one class.")
        return

    fpr = {}
    tpr = {}
    roc_auc = {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    roc_auc["macro"] = auc(all_fpr, mean_tpr)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(all_fpr, mean_tpr,
            label=f"Macro-average (AUC = {roc_auc['macro']:.2f})",
            linewidth=2)

    for i in range(n_classes):
        ax.plot(fpr[i], tpr[i],
                lw=1,
                label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    # Legend moved completely outside to right side, split into 2 columns
    ax.legend(bbox_to_anchor=(1.04, 0.5), loc="center left", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ==================== MAIN ==================== #
def main():
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        DATA_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS
    )
    num_classes = len(class_names)
    model = get_model(MODEL_NAME, num_classes)
    print(f"Model: {MODEL_NAME}, num_classes = {num_classes}")

    model = train_model(model, train_loader, val_loader,
                        num_epochs=NUM_EPOCHS,
                        lr=LEARNING_RATE,
                        weight_decay=WEIGHT_DECAY)

    evaluate_with_metrics_and_plots(model, test_loader, class_names)

if __name__ == "__main__":
    main()
