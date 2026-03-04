"""
Configuration de l'application
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Configuration de l'API"""
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = True
    
    # Modèle de classification
    model_path: str = "models/best_classifier.pth"
    label_encoder_path: str = "models/label_encoder.pkl"
    device: str = "cpu"  # "cuda" ou "cpu"

    # Modèle de génération de descriptions
    description_model_path: str = "models/description_generator"
    
    # Prédiction
    top_k: int = 3  # Nombre de prédictions à retourner
    
    # Limites
    max_image_size: int = 10485760  # 10MB
    allowed_extensions: str = "jpg,jpeg,png,webp"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Singleton pour récupérer la configuration"""
    return Settings()
