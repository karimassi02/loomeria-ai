import streamlit as st
import torch
from PIL import Image
import pickle
from models.classifier import FashionClassifier
from utils.transforms import get_val_transforms
import io

# Configuration de la page
st.set_page_config(
    page_title="Loom AI - Classification de Vêtements",
    page_icon="👔",
    layout="centered"
)

# Chemins des fichiers
CHECKPOINT_PATH = "checkpoints/best_classifier.pth"
LABEL_ENCODER_PATH = "data/label_encoder.pkl"
IMAGE_SIZE = 224

# Descriptions par catégorie (à personnaliser selon vos catégories)
CATEGORY_DESCRIPTIONS = {
    "Shirts": "Chemise élégante et polyvalente, parfaite pour toutes les occasions.",
    "Jeans": "Pantalon en denim confortable et intemporel.",
    "Dress": "Robe tendance qui allie style et confort.",
    "Shoes": "Chaussures confortables pour compléter votre tenue.",
    "T-shirt": "T-shirt décontracté, idéal pour le quotidien.",
    "Jacket": "Veste élégante pour rester au chaud avec style.",
    "Sweater": "Pull douillet et confortable pour les jours frais.",
    "Shorts": "Short léger, parfait pour les journées chaudes.",
    "Skirt": "Jupe tendance qui sublime votre silhouette.",
    "Coat": "Manteau chic pour affronter le froid avec élégance.",
}

@st.cache_resource
def load_model():
    """Charge le modèle et le label encoder"""
    # Charger le label encoder
    with open(LABEL_ENCODER_PATH, "rb") as f:
        label_encoder = pickle.load(f)
    
    num_classes = len(label_encoder.classes_)
    
    # Charger le modèle
    model = FashionClassifier(num_classes=num_classes)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    
    return model, label_encoder

def predict_image(image, model, label_encoder):
    """Fait une prédiction sur l'image"""
    transform = get_val_transforms(IMAGE_SIZE)
    
    # Préparer l'image
    image = image.convert("RGB")
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)  # Batch de taille 1
    
    # Prédire
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
        confidence = probs[0, pred_idx].item()
    
    return pred_label, confidence

def generate_title(category):
    """Génère un titre pour le vêtement"""
    return f"{category} Tendance"

def get_description(category):
    """Récupère la description de la catégorie"""
    return CATEGORY_DESCRIPTIONS.get(category, "Vêtement de qualité pour compléter votre garde-robe.")

def main():
    # Titre principal
    st.title("👔 Loom AI - Identification de Vêtements")
    st.markdown("### Uploadez une photo de vêtement pour découvrir sa catégorie")
    
    # Charger le modèle
    with st.spinner("Chargement du modèle..."):
        model, label_encoder = load_model()
    
    # Upload de l'image
    uploaded_file = st.file_uploader(
        "Choisissez une image...",
        type=["jpg", "jpeg", "png"],
        help="Formats acceptés : JPG, JPEG, PNG"
    )
    
    # Initialiser l'état de la caméra si ce n'est pas déjà fait
    if 'camera_enabled' not in st.session_state:
        st.session_state.camera_enabled = False
    
    # Bouton pour activer/désactiver la caméra
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("📷 " + ("Éteindre" if st.session_state.camera_enabled else "Prendre une") + " photo"):
            st.session_state.camera_enabled = not st.session_state.camera_enabled
            st.rerun()
    
    # Afficher la caméra seulement si activée
    camera_image = None
    if st.session_state.camera_enabled:
        camera_image = st.camera_input("Prenez une photo")
    
    # Déterminer quelle image utiliser
    image_source = uploaded_file or camera_image
    
    if image_source is not None:
        # Charger l'image
        image = Image.open(image_source)
        
        # Afficher l'image
        st.image(image, caption="Image uploadée", use_container_width=True)
        
        # Bouton de prédiction
        if st.button("🔍 Analyser le vêtement", type="primary"):
            with st.spinner("Analyse en cours..."):
                # Faire la prédiction
                category, confidence = predict_image(image, model, label_encoder)
                
                # Générer le titre et la description
                title = generate_title(category)
                description = get_description(category)
                
                # Afficher les résultats
                st.success("Analyse terminée !")
                
                # Créer une mise en page élégante
                st.markdown("---")
                st.markdown(f"## {title}")
                
                # Afficher la catégorie avec un badge
                st.markdown(f"**Catégorie :** `{category}`")
                
                # Barre de confiance
                st.markdown(f"**Confiance :** {confidence*100:.1f}%")
                st.progress(confidence)
                
                # Description
                st.markdown("### Description")
                st.info(description)
                
                # Informations supplémentaires
                with st.expander("ℹ️ Informations détaillées"):
                    st.write(f"- **Type détecté :** {category}")
                    st.write(f"- **Score de confiance :** {confidence:.4f}")
                    st.write(f"- **Nombre de classes :** {len(label_encoder.classes_)}")
    
    else:
        # Message d'accueil
        st.info("👆 Uploadez une image ou prenez une photo pour commencer l'analyse")
        
        # Afficher un exemple de catégories supportées
        with st.expander("📋 Catégories supportées"):
            cols = st.columns(3)
            for i, category in enumerate(label_encoder.classes_[:12]):  # Afficher les 12 premières
                with cols[i % 3]:
                    st.write(f"• {category}")

if __name__ == "__main__":
    main()
