# prepare_splits.py
"""
PHASE 2: Préparation des splits Train/Val/Test
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.data_loader import load_fashion_data, get_class_distribution, create_label_encoder
import pickle

def prepare_splits(
    csv_path="data/fashion-dataset/fashion-dataset/styles.csv",
    images_dir="data/fashion-dataset/fashion-dataset/images",
    train_size=0.7,
    val_size=0.15,
    test_size=0.15,
    min_samples_per_class=100,
    random_state=42
):
    """
    Prépare les splits train/val/test
    
    Args:
        csv_path: Chemin vers styles.csv
        images_dir: Chemin vers images/
        train_size: Proportion du train set
        val_size: Proportion du val set
        test_size: Proportion du test set
        min_samples_per_class: Nombre minimum d'images par classe
        random_state: Seed pour la reproductibilité
    """
    print("=" * 60)
    print("🔧 PHASE 2: PRÉPARATION DES SPLITS")
    print("=" * 60)
    
    # Charger les données
    df = load_fashion_data(csv_path, images_dir)
    
    # Filtrer les classes avec peu d'exemples
    print(f"\n🔍 Filtrage des classes avec moins de {min_samples_per_class} images...")
    class_counts = df['articleType']. value_counts()
    valid_classes = class_counts[class_counts >= min_samples_per_class].index
    
    df_filtered = df[df['articleType'].isin(valid_classes)]
    
    print(f"   Classes avant filtrage: {df['articleType'].nunique()}")
    print(f"   Classes après filtrage: {df_filtered['articleType'].nunique()}")
    print(f"   Images conservées: {len(df_filtered)} / {len(df)}")
    
    # Distribution finale
    print(f"\n📊 Distribution finale des classes:")
    final_dist = get_class_distribution(df_filtered)
    print(final_dist)
    
    # Créer le LabelEncoder
    print(f"\n🏷️  Création du LabelEncoder...")
    label_encoder = create_label_encoder(df_filtered)
    num_classes = len(label_encoder.classes_)
    print(f"   Nombre de classes: {num_classes}")
    print(f"   Classes: {label_encoder.classes_. tolist()}")
    
    # Split train et temp (val+test)
    print(f"\n✂️  Création des splits...")
    print(f"   Train: {train_size*100:.0f}%")
    print(f"   Val: {val_size*100:.0f}%")
    print(f"   Test: {test_size*100:.0f}%")
    
    train_df, temp_df = train_test_split(
        df_filtered,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=df_filtered['articleType']  # Maintenir la distribution
    )
    
    # Split val et test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / (val_size + test_size),
        random_state=random_state,
        stratify=temp_df['articleType']
    )
    
    print(f"\n✅ Splits créés:")
    print(f"   Train: {len(train_df)} images")
    print(f"   Val: {len(val_df)} images")
    print(f"   Test: {len(test_df)} images")
    
    # Sauvegarder les splits
    print(f"\n💾 Sauvegarde des splits...")
    os.makedirs('data', exist_ok=True)
    
    train_df.to_csv('data/train_split.csv', index=False)
    val_df.to_csv('data/val_split.csv', index=False)
    test_df.to_csv('data/test_split.csv', index=False)
    
    print(f"   ✅ data/train_split.csv")
    print(f"   ✅ data/val_split.csv")
    print(f"   ✅ data/test_split.csv")
    
    # Sauvegarder le LabelEncoder
    with open('data/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"   ✅ data/label_encoder.pkl")
    
    # Sauvegarder les métadonnées
    metadata = {
        'num_classes': num_classes,
        'classes': label_encoder.classes_. tolist(),
        'train_size': len(train_df),
        'val_size': len(val_df),
        'test_size': len(test_df),
        'total_size': len(df_filtered),
        'min_samples_per_class': min_samples_per_class,
        'random_state': random_state
    }
    
    import json
    with open('data/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"   ✅ data/metadata.json")
    
    print("\n" + "=" * 60)
    print("✅ PHASE 2 TERMINÉE!")
    print("=" * 60)
    print("\n📝 Prochaine étape: Lancer l'entraînement avec 'python train.py'")
    
    return train_df, val_df, test_df, label_encoder

if __name__ == "__main__":
    prepare_splits()