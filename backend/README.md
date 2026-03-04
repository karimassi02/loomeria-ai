# 🎨 Loomeria AI - Backend API

API FastAPI pour la classification de vêtements utilisant PyTorch.

## 📋 Prérequis

- Python 3.11+
- PyTorch
- Un modèle `.pth` entraîné

## 🚀 Installation

### 1. Créer l'environnement virtuel

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Configuration

Copie le fichier de configuration :

```bash
cp .env.example .env
```

Modifie `.env` selon tes besoins :

```env
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=True

MODEL_PATH=models/best_classifier.pth
DEVICE=cpu  # ou cuda si GPU
```

### 4. Ajouter ton modèle

Place ton fichier `.pth` dans le dossier `models/` :

```
backend/
├── models/
│   └── best_classifier.pth  # ← Ton modèle ici
```

## 🏃 Lancement

### Développement

```bash
# Depuis le dossier backend/
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Ou directement avec Python :

```bash
python -m app.main
```

L'API sera accessible sur : **http://localhost:8000**

Documentation interactive : **http://localhost:8000/docs**

### Production

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

## 🐳 Docker

### Avec Docker Compose (recommandé)

```bash
# Build et lance
docker-compose up --build

# En arrière-plan
docker-compose up -d

# Arrêter
docker-compose down
```

### Avec Docker seul

```bash
# Build
docker build -t loomeria-api .

# Run
docker run -p 8000:8000 -v ./models:/app/models loomeria-api
```

## 📡 Endpoints

### `GET /`
Page d'accueil de l'API

### `GET /health`
Health check
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

### `POST /classify`
Classifie un vêtement

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (image JPG, PNG, WEBP)

**Response:**
```json
{
  "titre": "T-shirt élégant",
  "description": "T-shirt détecté avec une confiance haute. Article de qualité.",
  "categorie": "T-shirt",
  "confidence": 0.9234,
  "class_id": 0
}
```

### `GET /categories`
Liste des catégories disponibles
```json
{
  "categories": {
    "0": "T-shirt",
    "1": "Pantalon",
    ...
  },
  "total": 10
}
```

## 🧪 Tester l'API

### Avec curl

```bash
curl -X POST http://localhost:8000/classify \
  -F "file=@test_image.jpg"
```

### Avec Python

```python
import requests

url = "http://localhost:8000/classify"
files = {"file": open("test_image.jpg", "rb")}

response = requests.post(url, files=files)
print(response.json())
```

### Avec JavaScript (fetch)

```javascript
const formData = new FormData();
formData.append('file', imageFile);

const response = await fetch('http://localhost:8000/classify', {
  method: 'POST',
  body: formData
});

const result = await response.json();
console.log(result);
```

## 🔧 Personnalisation

### Adapter le modèle

Modifie `app/model.py` :

1. **Architecture** : Remplace `ClothingClassifier` par ton architecture
2. **Catégories** : Met à jour `_load_categories()`
3. **Chargement** : Adapte `load_model()` si nécessaire

### Adapter le preprocessing

Modifie `app/preprocessing.py` :

- Ajuste `image_size` selon ton modèle
- Modifie les transformations (normalize, resize, etc.)
- Assure-toi que ça match ton entraînement !

### Générer de meilleures descriptions

Modifie dans `app/model.py` :

```python
def _generate_title(self, category: str) -> str:
    # Ajoute ta logique ici
    pass

def _generate_description(self, category: str, confidence: float) -> str:
    # Enrichis la description
    pass
```

Ou intègre un LLM (GPT, Claude, Llama) pour générer du contenu.

## 📁 Structure du projet

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # API FastAPI
│   ├── model.py             # Gestion du modèle PyTorch
│   ├── preprocessing.py     # Preprocessing images
│   ├── schemas.py           # Schémas Pydantic
│   └── config.py            # Configuration
├── models/
│   └── best_classifier.pth  # Ton modèle
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

## 🐛 Troubleshooting

### Le modèle ne charge pas

- Vérifie que `best_classifier.pth` existe dans `models/`
- Vérifie que l'architecture dans `model.py` match ton modèle
- Check les logs au démarrage

### Erreur CUDA

Si tu as `DEVICE=cuda` mais pas de GPU :
```env
DEVICE=cpu
```

### Image trop grande

Ajuste dans `.env` :
```env
MAX_IMAGE_SIZE=20971520  # 20MB
```

## 🚀 Prochaines étapes

- [ ] Ajouter un système de cache
- [ ] Intégrer un LLM pour descriptions riches
- [ ] Ajouter batch processing
- [ ] Métriques et monitoring
- [ ] Tests unitaires
- [ ] CI/CD

## 📝 License

MIT

---

**Fait avec ❤️ pour Loomeria**
