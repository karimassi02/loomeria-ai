# Composants

## ImageClassifier

Composant React complet pour uploader et classifier des images de vêtements.

### Utilisation

```tsx
import { ImageClassifier } from './components/ImageClassifier';

function App() {
  return <ImageClassifier />;
}
```

### Avec callback

```tsx
import { ImageClassifier } from './components/ImageClassifier';
import type { PredictionResponse } from './types';

function App() {
  const handlePrediction = (prediction: PredictionResponse) => {
    console.log('Prédiction reçue:', prediction);
    // Faire quelque chose avec le résultat
  };

  return <ImageClassifier onPrediction={handlePrediction} />;
}
```

### Avec URL personnalisée

```tsx
<ImageClassifier apiURL="http://votre-serveur:8000" />
```

### Props

- `onPrediction?: (prediction: PredictionResponse) => void` - Callback appelé après une prédiction réussie
- `apiURL?: string` - URL personnalisée pour l'API (défaut: http://localhost:8000)
