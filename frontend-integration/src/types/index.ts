/**
 * Types TypeScript pour l'API Loomeria AI
 */

export interface PredictionDetail {
  class_name: string;
  confidence: number;
}

export interface PredictionResponse {
  class_name: string;
  class_id: number;
  confidence: number;
  all_probabilities: Record<string, number>;
  top_predictions: PredictionDetail[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  num_classes: number;
  device: string;
}

export interface CategoriesResponse {
  categories: Record<string, string>;
  total: number;
}

export interface APIError {
  detail: string;
}
