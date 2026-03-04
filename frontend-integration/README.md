# Frontend Integration - Loomeria AI

Ce dossier contient les fichiers TypeScript/React pour intégrer l'API de classification de vêtements dans votre frontend.

## 📁 Structure

```
frontend-integration/
├── src/
│   ├── types/           # Types TypeScript
│   ├── services/        # Services API
│   └── components/      # Composants React
└── README.md
```

## 🚀 Utilisation

### 1. Copier les fichiers dans votre projet

Copiez le contenu de `src/` dans votre projet React/TypeScript existant.

### 2. Installer les dépendances (si nécessaire)

Les fichiers utilisent uniquement React et TypeScript standard. Aucune dépendance supplémentaire requise.

### 3. Démarrer le backend

```bash
cd ../backend
python start.py
```

L'API sera disponible sur http://localhost:8000

### 4. Utiliser le composant

```tsx
import { ImageClassifier } from './components/ImageClassifier';

function App() {
  return (
    <div>
      <ImageClassifier />
    </div>
  );
}
```

## 📡 API Endpoints

- `POST /predict` - Classifier une image
- `GET /health` - Vérifier l'état de l'API
- `GET /categories` - Liste des catégories disponibles

## 🔧 Configuration

Si votre backend utilise un port différent de 8000, modifiez l'URL dans `src/services/fashionAPI.ts` :

```typescript
const fashionAPI = new FashionAPI('http://localhost:VOTRE_PORT');
```

## 📝 Notes

- Ces fichiers sont des exemples à intégrer dans votre projet existant
- Adaptez les styles et la structure selon vos besoins
- Le backend doit être démarré pour que l'API fonctionne
