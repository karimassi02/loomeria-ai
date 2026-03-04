# explore_dataset.py
"""
Exploration rapide du dataset Fashion
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from utils.data_loader import load_fashion_data, get_class_distribution

def explore_dataset():
    """
    Explore le dataset et affiche des statistiques
    """
    print("=" * 60)
    print("🔍 EXPLORATION DU DATASET FASHION")
    print("=" * 60)
    
    # Chemins
    csv_path = "data/fashion-dataset/fashion-dataset/styles.csv"
    images_dir = "data/fashion-dataset/fashion-dataset/images"
    
    # Vérifier que les fichiers existent
    if not os.path.exists(csv_path):
        print(f"❌ Fichier non trouvé: {csv_path}")
        return
    
    if not os.path.exists(images_dir):
        print(f"❌ Dossier non trouvé: {images_dir}")
        return
    
    # Charger les données
    df = load_fashion_data(csv_path, images_dir)
    
    print("\n" + "=" * 60)
    print("📊 STATISTIQUES")
    print("=" * 60)
    
    # Colonnes disponibles
    print(f"\n📋 Colonnes disponibles: {df.columns.tolist()}")
    
    # Distribution des classes
    print(f"\n👕 Distribution des types de vêtements:\n")
    class_dist = get_class_distribution(df)
    print(class_dist.head(20))
    
    print(f"\n📈 Total de types différents: {len(class_dist)}")
    
    if len(class_dist) > 0:
        print(f"📈 Type le plus fréquent: {class_dist.index[0]} ({class_dist.iloc[0]} images)")
        print(f"📈 Type le moins fréquent: {class_dist.index[-1]} ({class_dist.iloc[-1]} images)")
    else:
        print("⚠️  Aucune donnée disponible pour l'analyse")
        return
    
    # Visualisation
    plt.figure(figsize=(12, 6))
    class_dist.head(15).plot(kind='bar')
    plt.title('Distribution des 15 types de vêtements les plus fréquents')
    plt.xlabel('Type de vêtement')
    plt.ylabel('Nombre d\'images')
    plt.xticks(rotation=45, ha='right')
    plt. tight_layout()
    
    # Créer le dossier outputs s'il n'existe pas
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/class_distribution.png', dpi=150, bbox_inches='tight')
    print(f"\n💾 Graphique sauvegardé: outputs/class_distribution.png")
    
    plt.show()
    
    # Afficher quelques exemples
    print(f"\n📸 Exemples d'entrées:\n")
    print(df[['id', 'articleType']].head(10))
    
    if 'productDisplayName' in df.columns:
        print(f"\n📝 Exemples de noms de produits:\n")
        print(df[['articleType', 'productDisplayName']].head(10))
    
    print("\n" + "=" * 60)
    print("✅ Exploration terminée!")
    print("=" * 60)

if __name__ == "__main__":
    explore_dataset()