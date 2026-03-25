"""
Schémas Pydantic pour la validation des données
"""
from pydantic import BaseModel, Field
from typing import Optional, List


class TopPrediction(BaseModel):
    """Prédiction individuelle"""
    type: str = Field(..., description="Type de vêtement")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance")


class ClassificationResponse(BaseModel):
    """Réponse de classification"""
    titre: str = Field(..., description="Titre du vêtement")
    description: str = Field(..., description="Description du vêtement")
    categorie: str = Field(..., description="Catégorie du vêtement")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance")
    class_id: int = Field(..., description="ID de la classe prédite")
    top_predictions: List[TopPrediction] = Field(..., description="Top-K prédictions")


class ErrorResponse(BaseModel):
    """Réponse d'erreur"""
    error: str = Field(..., description="Message d'erreur")
    detail: Optional[str] = Field(None, description="Détails de l'erreur")


class GenerateDescriptionRequest(BaseModel):
    """Requête de génération de description"""
    category: str = Field(..., description="Catégorie du produit")
    subcategory: str = Field(..., description="Sous-catégorie du produit")


class GenerateDescriptionResponse(BaseModel):
    """Réponse de génération de description"""
    description: str = Field(..., description="Description générée")
    category: str = Field(..., description="Catégorie utilisée")
    subcategory: str = Field(..., description="Sous-catégorie utilisée")


class HealthResponse(BaseModel):
    """Réponse health check"""
    status: str = Field(..., description="Statut de l'API")
    model_loaded: bool = Field(..., description="Modèle chargé ou non")
    description_model_loaded: bool = Field(False, description="Modèle de description chargé ou non")
    device: str = Field(..., description="Device utilisé (cpu/cuda)")


# Schemas compat frontend
class PredictionDetail(BaseModel):
    class_name: str = Field(..., description="Nom de la classe")
    confidence: float = Field(..., ge=0.0, le=1.0)

class PredictResponse(BaseModel):
    class_name: str
    class_id: int
    confidence: float
    all_probabilities: dict = {}
    top_predictions: List[PredictionDetail] = []

class GenerateTitleRequest(BaseModel):
    category: str
    subcategory: str

class GenerateTitleResponse(BaseModel):
    title: str
    category: str
    subcategory: str
