import argparse
import torch
from PIL import Image

from preprocessing import get_eval_transforms
from ghostnetv2_agrinet import build_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_classes", type=int, default=423)
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    idx_to_class = {v: k for k, v in checkpoint.get("class_to_idx", {}).items()}

    model = build_model(num_classes=args.num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = Image.open(args.image_path).convert("RGB")
    transform = get_eval_transforms(args.image_size)
    image_tensor = transform(image).unsqueeze(0).to(device)

    output = model(image_tensor)
    probs = torch.softmax(output, dim=1)
    confidence, pred_idx = torch.max(probs, dim=1)

    class_name = idx_to_class.get(pred_idx.item(), str(pred_idx.item()))
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence.item():.4f}")


if __name__ == "__main__":
    main()
