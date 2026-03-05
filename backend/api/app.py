"""
API FastAPI pour servir le modèle FashionClassifier
Utilise l'infrastructure existante du backend
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, List
import torch
from PIL import Image
import io
import sys
import json
from pathlib import Path
from loguru import logger

# Ajoute le dossier parent au path pour importer les modules backend
sys.path.append(str(Path(__file__).parent.parent))

from models.classifier import FashionClassifier
from utils.transforms import get_val_transforms
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import pickle

# Configuration du logger
logger.remove()
logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>")

app = FastAPI(
    title="Loomeria AI - Fashion Classifier API",
    description="API pour la classification de vêtements avec PyTorch",
    version="1.0.0"
)

# Configuration CORS pour permettre les requêtes depuis le frontend TypeScript
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # Ports React/Vite
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modèles Pydantic pour les réponses
class PredictionDetail(BaseModel):
    """Détail d'une prédiction individuelle"""
    class_name: str = Field(..., description="Nom de la classe")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance")

class PredictionResponse(BaseModel):
    """Réponse de prédiction complète"""
    class_name: str = Field(..., description="Classe principale prédite")
    class_id: int = Field(..., description="ID de la classe")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance principal")
    all_probabilities: Dict[str, float] = Field(..., description="Toutes les probabilités par classe")
    top_predictions: List[PredictionDetail] = Field(..., description="Top-K prédictions")

class HealthResponse(BaseModel):
    """Réponse du health check"""
    status: str
    model_loaded: bool
    num_classes: int
    device: str
    description_model_loaded: bool = False

class GenerateDescriptionRequest(BaseModel):
    """Requête de génération de description"""
    category: str = Field(..., description="Catégorie du produit")
    subcategory: str = Field(..., description="Sous-catégorie du produit")

class GenerateDescriptionResponse(BaseModel):
    """Réponse de génération de description"""
    description: str = Field(..., description="Description générée")
    category: str = Field(..., description="Catégorie utilisée")
    subcategory: str = Field(..., description="Sous-catégorie utilisée")

class GenerateTitleRequest(BaseModel):
    """Requête de génération de titre"""
    category: str = Field(..., description="Catégorie du produit")
    subcategory: str = Field(..., description="Sous-catégorie du produit")

class GenerateTitleResponse(BaseModel):
    """Réponse de génération de titre"""
    title: str = Field(..., description="Titre généré")
    category: str = Field(..., description="Catégorie utilisée")
    subcategory: str = Field(..., description="Sous-catégorie utilisée")

# Variables globales pour le modèle
device = None
model = None
label_encoder = None
categories = {}

# Variables globales pour le générateur de descriptions
desc_model = None
desc_tokenizer = None

def load_model_and_encoder():
    """Charge le modèle et le label encoder au démarrage"""
    global device, model, label_encoder, categories
    
    try:
        logger.info("=" * 60)
        logger.info("🚀 INITIALISATION DE L'API")
        logger.info("=" * 60)
        
        # Détermine le device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"🖥️  Device: {device}")
        
        # Chemins des fichiers
        model_path = Path(__file__).parent.parent / "models" / "best_classifier.pth"
        encoder_path = Path(__file__).parent.parent / "models" / "label_encoder.pkl"
        
        logger.info(f"📁 Chemins:")
        logger.info(f"  • Modèle: {model_path}")
        logger.info(f"  • Label encoder: {encoder_path}")
        
        # Vérifie que les fichiers existent
        if not model_path.exists():
            raise FileNotFoundError(f"❌ Modèle introuvable: {model_path}")
        if not encoder_path.exists():
            logger.warning(f"⚠️  Label encoder introuvable: {encoder_path}")
            logger.warning("⚠️  Utilisation de classes génériques")
        
        # Charge le label encoder
        logger.info("📊 Chargement du label encoder...")
        if encoder_path.exists():
            with open(encoder_path, "rb") as f:
                label_encoder = pickle.load(f)
            categories = {i: name for i, name in enumerate(label_encoder.classes_)}
            logger.success(f"✅ {len(categories)} classes chargées")
        else:
            # Fallback: 54 classes par défaut
            categories = {i: f"Classe_{i}" for i in range(54)}
            logger.warning(f"⚠️  Utilisation de {len(categories)} classes génériques")
        
        num_classes = len(categories)
        
        # Charge le modèle
        logger.info(f"🏗️  Initialisation FashionClassifier ({num_classes} classes)...")
        model = FashionClassifier(num_classes=num_classes)
        
        logger.info("💾 Chargement des poids du modèle...")
        state_dict = torch.load(model_path, map_location=device, weights_only=False)
        
        # Gère différents formats de sauvegarde
        if isinstance(state_dict, dict):
            if 'model' in state_dict:
                state_dict = state_dict['model']
            elif 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
        
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        
        logger.success("✅ Modèle chargé avec succès!")
        logger.info(f"  • Architecture: FashionClassifier (EfficientNet-B0)")
        logger.info(f"  • Paramètres: {sum(p.numel() for p in model.parameters()):,}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error("=" * 60)
        logger.error(f"❌ ERREUR LORS DU CHARGEMENT: {e}")
        logger.exception("Détails:")
        logger.error("=" * 60)
        raise

def load_description_model():
    """Charge le modèle GPT-2 fine-tuné pour la génération de descriptions"""
    global desc_model, desc_tokenizer

    desc_model_path = Path(__file__).parent.parent / "models" / "description_generator"

    if not desc_model_path.exists():
        logger.warning(f"⚠️  Modèle de description introuvable: {desc_model_path}")
        return

    try:
        logger.info("📝 Chargement du modèle de génération de descriptions...")
        desc_tokenizer = GPT2Tokenizer.from_pretrained(str(desc_model_path))
        desc_model = GPT2LMHeadModel.from_pretrained(str(desc_model_path))
        desc_model.to(device)
        desc_model.eval()
        logger.success("✅ Modèle de description chargé!")
    except Exception as e:
        logger.error(f"❌ Erreur chargement modèle de description: {e}")
        desc_model = None
        desc_tokenizer = None

@app.on_event("startup")
async def startup_event():
    """Événement au démarrage de l'API"""
    load_model_and_encoder()
    load_description_model()

@app.get("/", tags=["Root"])
async def root():
    """Page d'accueil de l'API"""
    return {
        "message": "Loomeria AI - Fashion Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "categories": "/categories"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Vérifie l'état de l'API et du modèle"""
    return HealthResponse(
        status="ok" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        num_classes=len(categories),
        device=str(device),
        description_model_loaded=desc_model is not None
    )

@app.get("/categories", tags=["Info"])
async def get_categories():
    """Retourne la liste des catégories disponibles"""
    return {
        "categories": categories,
        "total": len(categories)
    }

@app.get("/openapi.json", include_in_schema=False)
async def get_openapi_json():
    """Retourne et sauvegarde le schéma OpenAPI au format JSON"""
    openapi_schema = app.openapi()
    
    # Sauvegarde le fichier openapi.json dans le dossier backend
    backend_dir = Path(__file__).parent.parent
    openapi_path = backend_dir / "openapi.json"
    
    with open(openapi_path, 'w', encoding='utf-8') as f:
        json.dump(openapi_schema, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ OpenAPI schema sauvegardé: {openapi_path}")
    
    return JSONResponse(content=openapi_schema)

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(file: UploadFile = File(..., description="Image du vêtement (JPG, PNG, WEBP)")):
    """
    Classifie un vêtement à partir d'une image.
    
    Args:
        file: Fichier image uploadé
        
    Returns:
        Prédiction avec classe principale, confiance et top-K résultats
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        logger.info("=" * 60)
        logger.info("📸 NOUVELLE REQUÊTE DE CLASSIFICATION")
        logger.info(f"  • Fichier: {file.filename}")
        logger.info(f"  • Type: {file.content_type}")
        
        # Vérifie le type de fichier
        if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
            raise HTTPException(
                status_code=400,
                detail=f"Type de fichier non supporté: {file.content_type}"
            )
        
        # Lit et ouvre l'image
        logger.info("📖 Lecture de l'image...")
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        logger.info(f"  • Dimensions: {image.size}")
        
        # Prétraitement (transformations identiques au training)
        logger.info("🔧 Prétraitement...")
        transform = get_val_transforms(image_size=224)
        image_tensor = transform(image).unsqueeze(0).to(device)
        logger.info(f"  • Tensor shape: {image_tensor.shape}")
        
        # Prédiction
        logger.info("🔮 Prédiction...")
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # Classe principale
        confidence, predicted_idx = torch.max(probabilities, 0)
        predicted_idx = predicted_idx.item()
        confidence = confidence.item()
        predicted_class = categories.get(predicted_idx, f"Classe_{predicted_idx}")
        
        # Top-5 prédictions
        top_k = 5
        top_k_probs, top_k_indices = torch.topk(probabilities, min(top_k, len(categories)))
        
        top_predictions = [
            PredictionDetail(
                class_name=categories.get(idx.item(), f"Classe_{idx.item()}"),
                confidence=float(prob.item())
            )
            for prob, idx in zip(top_k_probs, top_k_indices)
        ]
        
        # Toutes les probabilités
        all_probs = {
            categories.get(i, f"Classe_{i}"): float(probabilities[i].item())
            for i in range(len(categories))
        }
        
        logger.success(f"✅ Prédiction: {predicted_class} ({confidence:.2%})")
        logger.info("=" * 60)
        
        return PredictionResponse(
            class_name=predicted_class,
            class_id=predicted_idx,
            confidence=confidence,
            all_probabilities=all_probs,
            top_predictions=top_predictions
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("=" * 60)
        logger.error(f"❌ ERREUR: {e}")
        logger.exception("Détails:")
        logger.error("=" * 60)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la classification: {str(e)}"
        )

@app.post("/generate-description", response_model=GenerateDescriptionResponse, tags=["Génération"])
async def generate_description(request: GenerateDescriptionRequest):
    """Génère une description de produit à partir de la catégorie et sous-catégorie."""
    if desc_model is None or desc_tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle de génération de descriptions n'est pas disponible"
        )

    try:
        logger.info(f"📝 Génération de description: {request.category} / {request.subcategory}")

        prompt = f"<|startoftext|>[Catégorie: {request.category}] [Sous-catégorie: {request.subcategory}]"
        input_ids = desc_tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = desc_model.generate(
                input_ids,
                max_new_tokens=80,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                pad_token_id=desc_tokenizer.pad_token_id,
                eos_token_id=desc_tokenizer.eos_token_id,
            )

        generated = desc_tokenizer.decode(output[0], skip_special_tokens=False)
        generated = generated.replace("<|startoftext|>", "").replace("<|endoftext|>", "").replace("<|pad|>", "")

        prefix = f"[Catégorie: {request.category}] [Sous-catégorie: {request.subcategory}]"
        if prefix in generated:
            generated = generated[generated.index(prefix) + len(prefix):]

        generated = generated.strip()
        logger.success(f"✅ Description générée: {generated[:80]}...")

        return GenerateDescriptionResponse(
            description=generated,
            category=request.category,
            subcategory=request.subcategory
        )
    except Exception as e:
        logger.error(f"❌ Erreur génération: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération: {str(e)}")


@app.post("/generate-title", response_model=GenerateTitleResponse, tags=["Génération"])
async def generate_title(request: GenerateTitleRequest):
    """Génère un titre de produit à partir de la catégorie et sous-catégorie."""
    if desc_model is None or desc_tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle de génération n'est pas disponible"
        )

    try:
        logger.info(f"📝 Génération de titre: {request.category} / {request.subcategory}")

        prompt = f"<|startoftext|>[Titre] [Catégorie: {request.category}] [Sous-catégorie: {request.subcategory}]"
        input_ids = desc_tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = desc_model.generate(
                input_ids,
                max_new_tokens=20,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                pad_token_id=desc_tokenizer.pad_token_id,
                eos_token_id=desc_tokenizer.eos_token_id,
            )

        generated = desc_tokenizer.decode(output[0], skip_special_tokens=False)
        generated = generated.replace("<|startoftext|>", "").replace("<|endoftext|>", "").replace("<|pad|>", "")

        prefix = f"[Titre] [Catégorie: {request.category}] [Sous-catégorie: {request.subcategory}]"
        if prefix in generated:
            generated = generated[generated.index(prefix) + len(prefix):]

        generated = generated.strip()
        logger.success(f"✅ Titre généré: {generated}")

        return GenerateTitleResponse(
            title=generated,
            category=request.category,
            subcategory=request.subcategory
        )
    except Exception as e:
        logger.error(f"❌ Erreur génération titre: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
