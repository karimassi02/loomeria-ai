/**
 * Service API pour communiquer avec le backend Loomeria AI
 */

import type {
  PredictionResponse,
  HealthResponse,
  CategoriesResponse,
  APIError,
} from '../types';

export class FashionAPI {
  private baseURL: string;

  constructor(baseURL: string = 'http://localhost:8000') {
    this.baseURL = baseURL;
  }

  /**
   * Classifier une image de vêtement
   */
  async predictImage(file: File): Promise<PredictionResponse> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseURL}/predict`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const error: APIError = await response.json();
      throw new Error(error.detail || `Erreur API: ${response.statusText}`);
    }

    return response.json();
  }

  /**
   * Vérifier l'état de l'API
   */
  async healthCheck(): Promise<HealthResponse> {
    const response = await fetch(`${this.baseURL}/health`);

    if (!response.ok) {
      throw new Error(`Erreur API: ${response.statusText}`);
    }

    return response.json();
  }

  /**
   * Récupérer la liste des catégories disponibles
   */
  async getCategories(): Promise<CategoriesResponse> {
    const response = await fetch(`${this.baseURL}/categories`);

    if (!response.ok) {
      throw new Error(`Erreur API: ${response.statusText}`);
    }

    return response.json();
  }

  /**
   * Tester la connexion à l'API
   */
  async isAvailable(): Promise<boolean> {
    try {
      const health = await this.healthCheck();
      return health.status === 'ok' && health.model_loaded;
    } catch {
      return false;
    }
  }
}

// Instance par défaut (peut être importée directement)
export const fashionAPI = new FashionAPI();
