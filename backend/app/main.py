"""
Application FastAPI pour la classification de vêtements
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger
import sys

from app.config import get_settings
from app.model import ModelManager, model_manager
from app.preprocessing import get_preprocessor
from app.schemas import (
    ClassificationResponse,
    ErrorResponse,
    HealthResponse,
    GenerateDescriptionRequest,
    GenerateDescriptionResponse,
)
from app.description_generator import DescriptionGenerator, description_generator


# Configuration du logger
logger.remove()
logger.add(sys.stdout, level="INFO")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application"""
    # Startup
    settings = get_settings()
    logger.info("=" * 60)
    logger.info("🚀 Démarrage de l'API Loomeria")
    logger.info("=" * 60)

    # Initialise et charge le modèle de classification
    global model_manager
    model_manager = ModelManager(
        model_path=settings.model_path,
        label_encoder_path=settings.label_encoder_path,
        device=settings.device
    )

    try:
        model_manager.load_model()
        logger.success("✅ Modèle de classification chargé")
    except Exception as e:
        logger.error(f"❌ Erreur chargement modèle classification : {e}")
        logger.warning("⚠️ L'API démarre mais les prédictions échoueront")

    # Initialise et charge le modèle de génération de descriptions
    global description_generator
    description_generator = DescriptionGenerator(
        model_path=settings.description_model_path,
        device=settings.device
    )

    if description_generator.load():
        logger.success("✅ Modèle de génération de descriptions chargé")
    else:
        logger.warning("⚠️ Modèle de description non disponible (endpoint /generate-description désactivé)")

    logger.success("=" * 60)
    logger.success("✅ API prête à recevoir des requêtes!")
    logger.success("=" * 60)
    
    yield
    
    # Shutdown
    logger.info("=" * 60)
    logger.info("🛑 Arrêt de l'API")
    logger.info("=" * 60)


# Initialisation de l'app
app = FastAPI(
    title="Loomeria AI - Classification API",
    description="API de classification de vêtements avec PyTorch",
    version="1.0.0",
    lifespan=lifespan
)

# CORS - À ADAPTER selon tes besoins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En prod, spécifie tes domaines
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Page d'accueil de l'API"""
    return {
        "message": "Bienvenue sur l'API Loomeria AI",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check"
)
async def health_check():
    """Vérifie l'état de l'API et du modèle"""
    settings = get_settings()
    
    return HealthResponse(
        status="healthy",
        model_loaded=model_manager is not None and model_manager.model is not None,
        description_model_loaded=description_generator is not None and description_generator.is_loaded,
        device=settings.device
    )


@app.post(
    "/classify",
    response_model=ClassificationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Image invalide"},
        500: {"model": ErrorResponse, "description": "Erreur serveur"}
    },
    tags=["Classification"],
    summary="Classifie un vêtement"
)
async def classify_clothing(
    file: UploadFile = File(..., description="Image du vêtement (JPG, PNG, WEBP)")
):
    """
    Classifie un vêtement à partir d'une image.
    
    Retourne :
    - titre : Titre généré pour le vêtement
    - description : Description générée
    - categorie : Catégorie détectée
    - confidence : Score de confiance (0-1)
    - class_id : ID de la classe prédite
    - top_predictions : Top-K prédictions avec types et confidences
    """
    settings = get_settings()
    preprocessor = get_preprocessor()
    
    logger.info("=" * 60)
    logger.info(f"📥 Nouvelle requête de classification")
    logger.info(f"  • Fichier: {file.filename}")
    logger.info(f"  • Content-Type: {file.content_type}")
    
    # Vérifie l'extension
    if not file.filename:
        logger.error("❌ Nom de fichier manquant")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nom de fichier manquant"
        )
    
    extension = file.filename.split(".")[-1].lower()
    allowed = settings.allowed_extensions.split(",")
    
    logger.info(f"  • Extension: .{extension}")
    
    if extension not in allowed:
        logger.error(f"❌ Extension non supportée: .{extension}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Extension non supportée. Extensions autorisées : {', '.join(allowed)}"
        )
    
    try:
        # Lit l'image
        logger.info("📖 Lecture de l'image...")
        image_bytes = await file.read()
        
        # Valide l'image
        is_valid, error_msg = preprocessor.validate_image(
            image_bytes, 
            settings.max_image_size
        )
        
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg
            )
        
        # Préprocessing
        logger.info(f"🔄 Preprocessing de l'image...")
        image_tensor = preprocessor.preprocess_from_bytes(image_bytes)
        
        # Prédiction
        result = model_manager.predict(image_tensor, top_k=settings.top_k)
        
        logger.success("=" * 60)
        logger.success(f"✅ Classification terminée avec succès!")
        logger.success(f"  • Catégorie: {result['categorie']}")
        logger.success(f"  • Confidence: {result['confidence']:.2%}")
        logger.success("=" * 60)
        
        return ClassificationResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("=" * 60)
        logger.error(f"❌ Erreur lors de la classification: {e}")
        logger.exception("Détails de l'erreur:")
        logger.error("=" * 60)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la classification : {str(e)}"
        )


@app.get("/categories", tags=["Info"])
async def get_categories():
    """Retourne la liste des catégories disponibles"""
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle non chargé"
        )

    return {
        "categories": model_manager.categories,
        "total": len(model_manager.categories)
    }


@app.post(
    "/generate-description",
    response_model=GenerateDescriptionResponse,
    responses={
        503: {"model": ErrorResponse, "description": "Modèle non disponible"},
        500: {"model": ErrorResponse, "description": "Erreur serveur"},
    },
    tags=["Génération"],
    summary="Génère une description de produit",
)
async def generate_description(request: GenerateDescriptionRequest):
    """
    Génère une description de produit mode à partir de la catégorie et sous-catégorie.
    Utilise un modèle GPT-2 fine-tuné sur des descriptions de produits de mode en français.
    """
    if description_generator is None or not description_generator.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle de génération de descriptions n'est pas disponible",
        )

    try:
        logger.info(f"📝 Génération de description pour {request.category} / {request.subcategory}")

        generated = description_generator.generate(
            category=request.category,
            subcategory=request.subcategory,
        )

        logger.success(f"✅ Description générée: {generated[:80]}...")

        return GenerateDescriptionResponse(
            description=generated,
            category=request.category,
            subcategory=request.subcategory,
        )
    except Exception as e:
        logger.error(f"❌ Erreur génération description: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la génération: {str(e)}",
        )


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )


from app.schemas import (
    PredictResponse,
    PredictionDetail as FrontendPredictionDetail,
    GenerateTitleRequest,
    GenerateTitleResponse,
)


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Classification"],
    summary="Alias /classify compatible frontend",
)
async def predict_clothing(
    file: UploadFile = File(..., description="Image du vetement"),
):
    """Endpoint compatible avec le frontend - delègue à /classify et adapte le format."""
    result = await classify_clothing(file)
    return PredictResponse(
        class_name=result.categorie,
        class_id=result.class_id,
        confidence=result.confidence,
        all_probabilities={},
        top_predictions=[
            FrontendPredictionDetail(class_name=p.type, confidence=p.confidence)
            for p in result.top_predictions
        ],
    )


@app.post(
    "/generate-title",
    response_model=GenerateTitleResponse,
    tags=["Génération"],
    summary="Génère un titre de produit",
)
async def generate_title(request: GenerateTitleRequest):
    """Génère un titre pour un produit mode à partir de la catégorie."""
    if model_manager is None or model_manager.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle non chargé",
        )
    title = model_manager._generate_title(request.category)
    return GenerateTitleResponse(
        title=title,
        category=request.category,
        subcategory=request.subcategory,
    )
