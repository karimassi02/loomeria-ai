"""
Preprocessing des images pour le modèle
"""
import torch
from PIL import Image
from typing import Tuple
from io import BytesIO
from loguru import logger

from utils.transforms import get_val_transforms


class ImagePreprocessor:
    """Préprocesseur d'images pour le modèle de classification"""
    
    def __init__(self, image_size: int = 224):
        """
        Args:
            image_size: Taille cible de l'image (hauteur, largeur)
        """
        self.image_size = image_size
        
        # Utilise les mêmes transformations que durant l'entraînement
        self.transform = get_val_transforms(image_size)
        
        logger.info(f"🖼️ ImagePreprocessor initialisé (taille: {image_size}x{image_size})")
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """
        Préprocess une image PIL
        
        Args:
            image: Image PIL à préprocesser
            
        Returns:
            Tensor PyTorch avec batch dimension [1, C, H, W]
        """
        logger.debug(f"  • Image originale: {image.size}, mode: {image.mode}")
        
        # Convertit en RGB si nécessaire
        if image.mode != 'RGB':
            logger.debug(f"  • Conversion de {image.mode} vers RGB")
            image = image.convert('RGB')
        
        # Applique les transformations
        tensor = self.transform(image)
        logger.debug(f"  • Tensor transformé: {tensor.shape}")
        
        # Ajoute la dimension batch
        tensor = tensor.unsqueeze(0)
        logger.debug(f"  • Tensor avec batch: {tensor.shape}")
        
        return tensor
    
    def preprocess_from_bytes(self, image_bytes: bytes) -> torch.Tensor:
        """
        Préprocess une image depuis des bytes
        
        Args:
            image_bytes: Bytes de l'image
            
        Returns:
            Tensor PyTorch préprocessé
        """
        logger.debug(f"  • Taille des bytes: {len(image_bytes)} bytes ({len(image_bytes)/1024:.1f} KB)")
        image = Image.open(BytesIO(image_bytes))
        return self.preprocess(image)
    
    @staticmethod
    def validate_image(image_bytes: bytes, max_size: int) -> Tuple[bool, str]:
        """
        Valide une image
        
        Args:
            image_bytes: Bytes de l'image
            max_size: Taille max en bytes
            
        Returns:
            Tuple (is_valid, error_message)
        """
        logger.debug(f"🔍 Validation de l'image...")
        
        # Vérifie la taille
        if len(image_bytes) > max_size:
            error_msg = f"Image trop grande (max {max_size / 1024 / 1024:.1f}MB)"
            logger.warning(f"⚠️ {error_msg}")
            return False, error_msg
        
        logger.debug(f"  ✓ Taille OK: {len(image_bytes)/1024:.1f} KB")
        
        # Vérifie que c'est une image valide
        try:
            image = Image.open(BytesIO(image_bytes))
            image.verify()  # Vérifie l'intégrité
            logger.debug(f"  ✓ Image valide: {image.size}, format: {image.format}")
            return True, ""
        except Exception as e:
            error_msg = f"Image invalide: {str(e)}"
            logger.error(f"❌ {error_msg}")
            return False, error_msg


# Instance globale du preprocesseur
preprocessor = ImagePreprocessor()


def get_preprocessor() -> ImagePreprocessor:
    """Récupère l'instance du preprocesseur"""
    return preprocessor
