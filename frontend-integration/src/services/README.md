# Services

## FashionAPI

Service pour communiquer avec l'API backend Loomeria AI.

### Utilisation

#### Utilisation de l'instance par défaut

```typescript
import { fashionAPI } from './services/fashionAPI';

// Classifier une image
const file = /* votre fichier File */;
const prediction = await fashionAPI.predictImage(file);

// Vérifier l'état de l'API
const health = await fashionAPI.healthCheck();

// Récupérer les catégories
const categories = await fashionAPI.getCategories();

// Tester la disponibilité
const isAvailable = await fashionAPI.isAvailable();
```

#### Créer une instance personnalisée

```typescript
import { FashionAPI } from './services/fashionAPI';

const api = new FashionAPI('http://votre-serveur:8000');
const prediction = await api.predictImage(file);
```

### Méthodes

- `predictImage(file: File): Promise<PredictionResponse>` - Classifier une image
- `healthCheck(): Promise<HealthResponse>` - Vérifier l'état de l'API
- `getCategories(): Promise<CategoriesResponse>` - Récupérer les catégories
- `isAvailable(): Promise<boolean>` - Tester si l'API est disponible

### Gestion des erreurs

```typescript
try {
  const prediction = await fashionAPI.predictImage(file);
} catch (error) {
  console.error('Erreur:', error.message);
}
```
