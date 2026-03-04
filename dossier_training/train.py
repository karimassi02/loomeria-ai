import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import pickle
from tqdm import tqdm
import os

from utils.data_loader import FashionDataset, create_label_encoder
from utils.transforms import get_train_transforms, get_val_transforms
from models.classifier import FashionClassifier

# Chemins des splits et images
train_csv = "data/train_split.csv"
val_csv = "data/val_split.csv"
images_dir = "data/fashion-dataset/fashion-dataset/images"
label_encoder_path = "data/label_encoder.pkl"
checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# Hyperparamètres
batch_size = 32
num_epochs = 16
lr = 2e-4
image_size = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("\n=== PHASE 3 : ENTRAINEMENT ===\n")

    # 1. Charger les DataFrames
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    # 2. LabelEncoder
    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    num_classes = len(label_encoder.classes_)

    # 3. Dataset et DataLoader
    train_dataset = FashionDataset(train_df, images_dir, transform=get_train_transforms(image_size), label_encoder=label_encoder)
    val_dataset = FashionDataset(val_df, images_dir, transform=get_val_transforms(image_size), label_encoder=label_encoder)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 4. Modèle
    model = FashionClassifier(num_classes=num_classes).to(device)

    # 5. Critère et optimiseur
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)

    best_val_acc = 0
    for epoch in range(1, num_epochs+1):
        print(f"\n--- Epoch {epoch}/{num_epochs} ---")
        # Entraînement
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        for images, labels, _ in tqdm(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total

        print(f"Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"Val   Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc*100:.2f}%")

        lr_scheduler.step(val_loss/len(val_loader))
        
        # Sauvegarder le meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(checkpoint_dir, "best_classifier.pth")
            torch.save(model.state_dict(), best_path)
            print(f"✅ Nouveau best model sauvegardé à : {best_path}")

    print("\n=== Entraînement terminé ===")
    print(f"Meilleure val_acc : {best_val_acc*100:.2f}%")

if __name__ == "__main__":
    main()