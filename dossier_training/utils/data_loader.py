# utils/data_loader.py
"""
Chargement et gestion des données du dataset Fashion
"""

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder

class FashionDataset(Dataset):
    """
    Dataset PyTorch pour les images de vêtements
    """
    def __init__(self, df, images_dir, transform=None, label_encoder=None):
        """
        Args:
            df: DataFrame avec colonnes 'id' et 'articleType'
            images_dir: Chemin vers le dossier des images
            transform: Transformations à appliquer aux images
            label_encoder: LabelEncoder pour les labels
        """
        self.df = df. reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.label_encoder = label_encoder
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Récupérer l'ID de l'image
        img_id = self.df.iloc[idx]['id']
        img_path = os.path.join(self.images_dir, f"{img_id}.jpg")
        
        # Charger l'image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Erreur lors du chargement de {img_path}: {e}")
            # Retourner une image noire en cas d'erreur
            image = Image.new('RGB', (224, 224), color='black')
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        # Récupérer le label
        label = self.df.iloc[idx]['articleType']
        if self.label_encoder:
            label = self.label_encoder. transform([label])[0]
        
        return image, label, img_id

def load_fashion_data(csv_path, images_dir):
    """
    Charge le dataset Fashion depuis le CSV
    
    Args:
        csv_path: Chemin vers styles.csv
        images_dir: Chemin vers le dossier images/
        
    Returns:
        DataFrame nettoyé
    """
    print(f"📂 Chargement du dataset depuis {csv_path}...")
    
    # Charger le CSV
    df = pd.read_csv(csv_path, on_bad_lines='skip')
    
    print(f"   Nombre total d'entrées: {len(df)}")
    
    # Vérifier que les colonnes nécessaires existent
    required_columns = ['id', 'articleType']
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans le CSV: {missing_cols}")
    
    # Supprimer les lignes avec articleType manquant
    initial_len = len(df)
    df = df.dropna(subset=['articleType'])
    print(f"   Lignes avec articleType manquant supprimées: {initial_len - len(df)}")
    
    # Vérifier que les images existent
    df['image_exists'] = df['id'].apply(
        lambda x: os.path.exists(os.path.join(images_dir, f"{x}.jpg"))
    )
    
    images_missing = (~df['image_exists']).sum()
    if images_missing > 0:
        print(f"   ⚠️  Images manquantes: {images_missing}")
        df = df[df['image_exists']]
    
    df = df.drop('image_exists', axis=1)
    
    print(f"✅ Dataset chargé: {len(df)} exemples")
    print(f"   Types de vêtements uniques: {df['articleType']. nunique()}")
    
    return df

def create_label_encoder(df):
    """
    Crée un LabelEncoder pour les types de vêtements
    
    Args:
        df: DataFrame avec colonne 'articleType'
        
    Returns:
        LabelEncoder fitted
    """
    le = LabelEncoder()
    le.fit(df['articleType'])
    return le

def get_class_distribution(df):
    """
    Retourne la distribution des classes
    """
    return df['articleType']. value_counts()