"""
Modèle PyTorch pour la classification de vêtements
"""
import torch
import pickle
from pathlib import Path
from typing import Dict, Any, List
from loguru import logger

from models.classifier import FashionClassifier


class ModelManager:
    """Gestionnaire du modèle PyTorch"""
    
    def __init__(self, model_path: str, label_encoder_path: str = "models/label_encoder.pkl", device: str = "cpu"):
        self.model_path = Path(model_path)
        self.label_encoder_path = Path(label_encoder_path)
        self.device = torch.device(device)
        self.model = None
        self.label_encoder = None
        self.categories = {}
        
        logger.info(f"📁 Initialisation ModelManager")
        logger.info(f"  • Modèle: {self.model_path}")
        logger.info(f"  • Label encoder: {self.label_encoder_path}")
        logger.info(f"  • Device: {self.device}")
        
    def _load_label_encoder(self) -> None:
        """Charge le label encoder depuis le fichier pickle"""
        try:
            logger.info(f"📊 Chargement du label encoder...")
            
            if not self.label_encoder_path.exists():
                logger.warning(f"⚠️ Label encoder introuvable: {self.label_encoder_path}")
                logger.warning("⚠️ Utilisation des catégories par défaut")
                # Catégories par défaut si pas de label encoder
                self.categories = {i: f"Classe_{i}" for i in range(10)}
                return
            
            with open(self.label_encoder_path, "rb") as f:
                self.label_encoder = pickle.load(f)
            
            # Crée le mapping ID -> Nom de classe
            self.categories = {
                i: class_name 
                for i, class_name in enumerate(self.label_encoder.classes_)
            }
            
            logger.success(f"✅ Label encoder chargé: {len(self.categories)} classes")
            logger.info(f"  Classes: {list(self.categories.values())}")
            
        except Exception as e:
            logger.error(f"❌ Erreur chargement label encoder: {e}")
            # Fallback sur catégories par défaut
            self.categories = {i: f"Classe_{i}" for i in range(10)}
            logger.warning(f"⚠️ Utilisation de {len(self.categories)} catégories par défaut")
    
    def load_model(self) -> None:
        """Charge le modèle PyTorch"""
        try:
            logger.info(f"🔄 Chargement du modèle depuis {self.model_path}")
            
            # Vérifie que le fichier existe
            if not self.model_path.exists():
                raise FileNotFoundError(f"❌ Modèle introuvable: {self.model_path}")
            
            # Charge d'abord le label encoder pour connaître le nombre de classes
            self._load_label_encoder()
            num_classes = len(self.categories)
            
            logger.info(f"🏗️ Initialisation du modèle FashionClassifier ({num_classes} classes)")
            
            # Initialise le modèle avec le bon nombre de classes
            self.model = FashionClassifier(num_classes=num_classes)
            
            logger.info(f"💾 Chargement du state_dict depuis {self.model_path.name}")
            
            # Charge le state_dict
            state_dict = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=False
            )
            
            # Si c'est un dict avec une clé 'model' ou 'state_dict', extraire
            if isinstance(state_dict, dict):
                if 'model' in state_dict:
                    state_dict = state_dict['model']
                elif 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
            
            # Charge les poids dans le modèle
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                logger.warning(f"  ⚠️ Clés manquantes ({len(missing_keys)}): {missing_keys[:3]}...")
            if unexpected_keys:
                logger.warning(f"  ⚠️ Clés inattendues ({len(unexpected_keys)}): {unexpected_keys[:3]}...")
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.success(f"✅ Modèle chargé avec succès sur {self.device}")
            logger.info(f"  • Architecture: FashionClassifier (EfficientNet-B0)")
            logger.info(f"  • Classes: {num_classes}")
            logger.info(f"  • Device: {self.device}")
            logger.info(f"  • Paramètres: {sum(p.numel() for p in self.model.parameters()):,}")
            
        except Exception as e:
            logger.error(f"❌ Erreur lors du chargement du modèle: {e}")
            logger.exception("Détails de l'erreur:")
            raise
    
    def predict(self, image_tensor: torch.Tensor, top_k: int = 3) -> Dict[str, Any]:
        """
        Fait une prédiction sur une image avec top-K résultats
        
        Args:
            image_tensor: Tensor préprocessé de l'image
            top_k: Nombre de classes à retourner (défaut: 3)
            
        Returns:
            Dict avec titre, description, catégorie, confidence, et top_k prédictions
        """
        if self.model is None:
            raise RuntimeError("❌ Le modèle n'est pas chargé. Appelez load_model() d'abord.")
        
        try:
            logger.info(f"🔮 Début de la prédiction (top-{top_k})")
            
            # Met le tensor sur le bon device
            image_tensor = image_tensor.to(self.device)
            logger.debug(f"  • Tensor shape: {image_tensor.shape}")
            logger.debug(f"  • Device: {image_tensor.device}")
            
            # Prédiction
            with torch.no_grad():
                logger.debug("  • Forward pass...")
                outputs = self.model(image_tensor)
                logger.debug(f"  • Outputs shape: {outputs.shape}")
                
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                logger.debug(f"  • Probabilities shape: {probabilities.shape}")
            
            # Top-K prédictions
            top_k = min(top_k, len(self.categories))  # Limite au nombre de classes
            top_k_probs, top_k_indices = torch.topk(probabilities, top_k)
            
            # Convertit en listes Python
            top_k_probs = top_k_probs.cpu().numpy()
            top_k_indices = top_k_indices.cpu().numpy()
            
            logger.info(f"  • Top-{top_k} classes détectées:")
            top_k_predictions = []
            for i, (idx, prob) in enumerate(zip(top_k_indices, top_k_probs), 1):
                class_name = self.categories.get(int(idx), f"Classe_{idx}")
                confidence = float(prob)
                top_k_predictions.append({
                    "type": class_name,
                    "confidence": round(confidence, 4)
                })
                logger.info(f"    {i}. {class_name} ({confidence:.2%})")
            
            # Meilleure prédiction
            best_class_idx = int(top_k_indices[0])
            best_category = self.categories.get(best_class_idx, f"Classe_{best_class_idx}")
            best_confidence = float(top_k_probs[0])
            
            # Génère titre et description
            title = self._generate_title(best_category)
            description = self._generate_description(best_category, best_confidence)
            
            result = {
                "titre": title,
                "description": description,
                "categorie": best_category,
                "confidence": round(best_confidence, 4),
                "class_id": best_class_idx,
                "top_predictions": top_k_predictions
            }
            
            logger.success(f"✅ Prédiction réussie: {best_category} ({best_confidence:.2%})")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Erreur lors de la prédiction: {e}")
            logger.exception("Détails de l'erreur:")
            raise
    
    def _generate_title(self, category: str) -> str:
        """
        Génère un titre attractif basé sur la catégorie
        
        Args:
            category: Nom de la catégorie détectée
            
        Returns:
            Titre généré
        """
        # Mapping de catégories vers des adjectifs et styles
        style_variations = {
            "default": ["élégant", "tendance", "moderne", "stylé", "chic"],
        }
        
        # Utilise un adjectif basé sur la catégorie (déterministe)
        adjectives = style_variations.get("default", ["élégant"])
        # Hash simple du nom pour choisir un adjectif de manière cohérente
        idx = sum(ord(c) for c in category) % len(adjectives)
        adjective = adjectives[idx]
        
        return f"{category} {adjective}"
    
    def _generate_description(self, category: str, confidence: float) -> str:
        """
        Génère une description enrichie
        
        Args:
            category: Nom de la catégorie
            confidence: Score de confiance
            
        Returns:
            Description générée
        """
        # Texte basé sur le niveau de confiance
        if confidence > 0.9:
            confidence_text = "très haute confiance"
            quality_text = "Article de qualité premium identifié avec précision."
        elif confidence > 0.75:
            confidence_text = "haute confiance"
            quality_text = "Article de qualité supérieure."
        elif confidence > 0.6:
            confidence_text = "bonne confiance"
            quality_text = "Article correctement identifié."
        else:
            confidence_text = "confiance moyenne"
            quality_text = "Vérification recommandée."
        
        return f"{category} détecté avec {confidence_text}. {quality_text}"


# Instance globale du gestionnaire (sera initialisée au démarrage de l'API)
model_manager: ModelManager | None = None


def get_model_manager() -> ModelManager:
    """Récupère l'instance du gestionnaire de modèle"""
    if model_manager is None:
        raise RuntimeError("Le gestionnaire de modèle n'est pas initialisé")
    return model_manager
