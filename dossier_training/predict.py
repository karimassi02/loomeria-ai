import torch
from PIL import Image
import pandas as pd
import pickle
from torchvision import transforms
import argparse

from models.classifier import FashionClassifier
from utils.transforms import get_val_transforms

def load_label_encoder(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def predict_image(image_path, checkpoint_path, label_encoder_path, image_size=224):
    # label_encoder
    label_encoder = load_label_encoder(label_encoder_path)
    num_classes = len(label_encoder.classes_)

    # Charger modèle
    model = FashionClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    # Préparer image
    transform = get_val_transforms(image_size)
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # Batch de taille 1

    # Prédire
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
        conf = probs[0, pred_idx].item()

    return pred_label, conf

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Chemin vers l'image à tester")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_classifier.pth", help="Chemin vers checkpoint")
    parser.add_argument("--label_encoder", type=str, default="data/label_encoder.pkl", help="Chemin vers le label encoder")
    args = parser.parse_args()

    pred, conf = predict_image(args.image, args.checkpoint, args.label_encoder)
    print(f"\nRésultat:\nType détecté: {pred}\nConfiance: {conf:.2f}")