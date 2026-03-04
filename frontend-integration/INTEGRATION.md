# Guide d'Intégration

## 🎯 Objectif

Ce guide explique comment intégrer l'API de classification de vêtements dans votre projet React/TypeScript existant.

## 📋 Prérequis

- Node.js et npm/yarn installés
- Un projet React/TypeScript existant
- Le backend Python démarré sur http://localhost:8000

## 🚀 Étapes d'intégration

### 1. Copier les fichiers

Copiez les fichiers de ce dossier dans votre projet :

```
Votre Projet/
├── src/
│   ├── types/
│   │   └── index.ts          ← Copiez depuis frontend-integration/src/types/
│   ├── services/
│   │   └── fashionAPI.ts     ← Copiez depuis frontend-integration/src/services/
│   └── components/
│       └── ImageClassifier.tsx  ← Copiez depuis frontend-integration/src/components/
```

### 2. Utiliser le composant

#### Option A : Composant autonome

```tsx
// App.tsx
import { ImageClassifier } from './components/ImageClassifier';

function App() {
  return (
    <div className="App">
      <h1>Mon Application</h1>
      <ImageClassifier />
    </div>
  );
}

export default App;
```

#### Option B : Avec personnalisation

```tsx
import { ImageClassifier } from './components/ImageClassifier';
import type { PredictionResponse } from './types';

function App() {
  const handlePrediction = (prediction: PredictionResponse) => {
    console.log('Catégorie:', prediction.class_name);
    console.log('Confiance:', prediction.confidence);
    
    // Faire quelque chose avec le résultat
    // Par exemple, enregistrer dans votre état global, envoyer à votre backend, etc.
  };

  return (
    <ImageClassifier 
      onPrediction={handlePrediction}
      apiURL="http://localhost:8000"
    />
  );
}
```

#### Option C : Utiliser uniquement le service API

Si vous voulez créer votre propre UI :

```tsx
import { useState } from 'react';
import { fashionAPI } from './services/fashionAPI';
import type { PredictionResponse } from './types';

function MyCustomComponent() {
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    try {
      const result = await fashionAPI.predictImage(file);
      setPrediction(result);
    } catch (error) {
      console.error('Erreur:', error);
    }
  };

  return (
    <div>
      <input type="file" onChange={handleFileUpload} />
      {prediction && (
        <div>
          <p>Catégorie: {prediction.class_name}</p>
          <p>Confiance: {(prediction.confidence * 100).toFixed(2)}%</p>
        </div>
      )}
    </div>
  );
}
```

### 3. Personnaliser les styles

Le composant `ImageClassifier` utilise des styles inline. Pour les personnaliser :

1. **Remplacer les styles inline** par des classes CSS
2. **Utiliser un système de design** (Material-UI, Chakra UI, etc.)
3. **Adapter les couleurs** à votre charte graphique

Exemple avec des classes CSS :

```tsx
// ImageClassifier.tsx (modifié)
<div className="classifier-container">
  <h2 className="classifier-title">Fashion Classifier</h2>
  {/* ... */}
</div>
```

```css
/* styles.css */
.classifier-container {
  max-width: 600px;
  margin: 0 auto;
  padding: 20px;
}

.classifier-title {
  text-align: center;
  color: #333;
}
```

### 4. Configuration de l'URL de l'API

Si votre backend utilise un port différent ou une URL différente :

```tsx
// Méthode 1 : Via les props du composant
<ImageClassifier apiURL="http://votre-serveur:8080" />

// Méthode 2 : Modifier le service directement
// Dans fashionAPI.ts
export const fashionAPI = new FashionAPI('http://votre-serveur:8080');

// Méthode 3 : Utiliser des variables d'environnement
const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';
export const fashionAPI = new FashionAPI(API_URL);
```

## 🔧 Dépannage

### L'API n'est pas disponible

1. Vérifiez que le backend est démarré :
   ```bash
   cd backend
   python start.py
   ```

2. Vérifiez que le port 8000 est accessible :
   - Ouvrez http://localhost:8000/docs dans votre navigateur

3. Vérifiez les CORS :
   - Le backend autorise les requêtes depuis `http://localhost:3000` et `http://localhost:5173`
   - Si vous utilisez un autre port, ajoutez-le dans [`backend/api/app.py`](../backend/api/app.py)

### Erreurs TypeScript

Si vous avez des erreurs TypeScript, assurez-vous que :
- Les types sont correctement importés depuis `./types`
- Votre `tsconfig.json` inclut le dossier `src`

### Erreurs de CORS

Si vous avez des erreurs CORS, ajoutez votre URL dans le backend :

```python
# backend/api/app.py
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://votre-url:votre-port"  # Ajoutez votre URL ici
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## 📚 Documentation API

Consultez la documentation interactive de l'API :
- Swagger UI : http://localhost:8000/docs
- ReDoc : http://localhost:8000/redoc

## 💡 Exemples avancés

### Utiliser avec Redux

```tsx
import { useDispatch } from 'react-redux';
import { setPrediction } from './store/fashionSlice';

function MyComponent() {
  const dispatch = useDispatch();

  const handlePrediction = (prediction: PredictionResponse) => {
    dispatch(setPrediction(prediction));
  };

  return <ImageClassifier onPrediction={handlePrediction} />;
}
```

### Utiliser avec React Query

```tsx
import { useMutation } from '@tanstack/react-query';
import { fashionAPI } from './services/fashionAPI';

function MyComponent() {
  const mutation = useMutation({
    mutationFn: (file: File) => fashionAPI.predictImage(file),
  });

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      mutation.mutate(file);
    }
  };

  return (
    <div>
      <input type="file" onChange={handleFileUpload} />
      {mutation.isLoading && <p>Classification en cours...</p>}
      {mutation.data && (
        <p>Résultat: {mutation.data.class_name}</p>
      )}
    </div>
  );
}
```
