import argparse
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm

from preprocessing import get_eval_transforms
from ghostnetv2_agrinet import build_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_classes", type=int, default=423)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()

    os.makedirs("results/predictions", exist_ok=True)
    os.makedirs("results/confusion_matrix", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = ImageFolder(os.path.join(args.data_dir, "test"), transform=get_eval_transforms(args.image_size))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(num_classes=args.num_classes).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []

    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        y_pred.extend(preds)
        y_true.extend(labels.numpy())

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    pd.DataFrame([metrics]).to_csv("results/classification_metrics.csv", index=False)
    pd.DataFrame(classification_report(y_true, y_pred, target_names=test_ds.classes, output_dict=True, zero_division=0)).transpose().to_csv("results/classification_report.csv")
    pd.DataFrame(confusion_matrix(y_true, y_pred)).to_csv("results/confusion_matrix/confusion_matrix.csv", index=False)

    print(metrics)


if __name__ == "__main__":
    main()
