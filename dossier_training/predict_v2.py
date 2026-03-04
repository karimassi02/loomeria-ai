import torch
from PIL import Image
import pickle
from torchvision import transforms
import argparse

from models.classifier import FashionClassifier
from utils.transforms import get_val_transforms

def load_label_encoder(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def predict_top_k(image_path, checkpoint_path, label_encoder_path, k=3, image_size=224):
    # Charger le label encoder
    label_encoder = load_label_encoder(label_encoder_path)
    num_classes = len(label_encoder.classes_)

    # Charger le modèle et son état
    model = FashionClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    # Préparer l'image
    transform = get_val_transforms(image_size)
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # batch size 1

    # Prédire
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    # Prendre les K classes les plus probables
    top_k_idx = probs.argsort()[-k:][::-1]
    top_k_classes = label_encoder.inverse_transform(top_k_idx)
    top_k_confidences = probs[top_k_idx]

    # Pack résultats
    results = [{"type": cls, "confidence": float(f"{conf:.4f}")} for cls, conf in zip(top_k_classes, top_k_confidences)]
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Chemin vers l'image à tester")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_classifier.pth", help="Chemin vers checkpoint")
    parser.add_argument("--label_encoder", type=str, default="data/label_encoder.pkl", help="Chemin vers le label encoder")
    parser.add_argument("--topk", type=int, default=3, help="Nombre de classes à afficher")
    args = parser.parse_args()

    results = predict_top_k(args.image, args.checkpoint, args.label_encoder, k=args.topk)

    print("\nPrédictions (" + str(args.topk) + " types les plus probables) :")
    for i, res in enumerate(results, 1):
        print(f"{i}. {res['type']} (Confiance : {res['confidence']:.2f})")