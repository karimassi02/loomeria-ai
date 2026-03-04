/**
 * Composant React pour classifier des images de vêtements
 */

import React, { useState, useEffect } from 'react';
import { fashionAPI } from '../services/fashionAPI';
import type { PredictionResponse } from '../types';

interface ImageClassifierProps {
  onPrediction?: (prediction: PredictionResponse) => void;
  apiURL?: string;
}

export const ImageClassifier: React.FC<ImageClassifierProps> = ({
  onPrediction,
  apiURL,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [apiAvailable, setApiAvailable] = useState<boolean | null>(null);

  // Vérifier la disponibilité de l'API au chargement
  useEffect(() => {
    const checkAPI = async () => {
      const api = apiURL ? new fashionAPI.constructor(apiURL) : fashionAPI;
      const available = await (api as typeof fashionAPI).isAvailable();
      setApiAvailable(available);
    };
    checkAPI();
  }, [apiURL]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      // Vérifier le type de fichier
      if (!file.type.startsWith('image/')) {
        setError('Veuillez sélectionner une image valide');
        return;
      }

      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setPrediction(null);
      setError(null);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);

    try {
      const api = apiURL ? new fashionAPI.constructor(apiURL) : fashionAPI;
      const result = await (api as typeof fashionAPI).predictImage(selectedFile);
      setPrediction(result);
      
      // Callback optionnel pour le parent
      if (onPrediction) {
        onPrediction(result);
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Erreur inconnue';
      setError(errorMessage);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreview(null);
    setPrediction(null);
    setError(null);
  };

  return (
    <div style={styles.container}>
      <h2 style={styles.title}>🎨 Fashion Classifier</h2>

      {/* Statut de l'API */}
      {apiAvailable === false && (
        <div style={styles.alert}>
          ⚠️ L'API n'est pas disponible. Assurez-vous que le backend est démarré sur le port 8000.
        </div>
      )}

      {/* Upload de fichier */}
      <div style={styles.uploadSection}>
        <input
          type="file"
          accept="image/*"
          onChange={handleFileChange}
          style={styles.fileInput}
          disabled={loading}
        />
      </div>

      {/* Prévisualisation de l'image */}
      {preview && (
        <div style={styles.previewSection}>
          <img src={preview} alt="Preview" style={styles.previewImage} />
        </div>
      )}

      {/* Boutons d'action */}
      <div style={styles.buttonGroup}>
        <button
          onClick={handleSubmit}
          disabled={!selectedFile || loading || apiAvailable === false}
          style={{
            ...styles.button,
            ...styles.primaryButton,
            ...((!selectedFile || loading || apiAvailable === false) && styles.disabledButton),
          }}
        >
          {loading ? '⏳ Classification en cours...' : '🔍 Classifier'}
        </button>

        {selectedFile && (
          <button
            onClick={handleReset}
            disabled={loading}
            style={{
              ...styles.button,
              ...styles.secondaryButton,
            }}
          >
            🔄 Réinitialiser
          </button>
        )}
      </div>

      {/* Erreur */}
      {error && (
        <div style={styles.error}>
          ❌ {error}
        </div>
      )}

      {/* Résultats */}
      {prediction && (
        <div style={styles.results}>
          <h3 style={styles.resultsTitle}>📊 Résultats</h3>
          
          <div style={styles.mainResult}>
            <div style={styles.resultRow}>
              <strong>Catégorie:</strong>
              <span style={styles.resultValue}>{prediction.class_name}</span>
            </div>
            <div style={styles.resultRow}>
              <strong>Confiance:</strong>
              <span style={styles.resultValue}>
                {(prediction.confidence * 100).toFixed(2)}%
              </span>
            </div>
          </div>

          {/* Top prédictions */}
          {prediction.top_predictions && prediction.top_predictions.length > 1 && (
            <div style={styles.topPredictions}>
              <h4 style={styles.topPredictionsTitle}>🏆 Top prédictions</h4>
              <ul style={styles.predictionList}>
                {prediction.top_predictions.map((pred, index) => (
                  <li key={index} style={styles.predictionItem}>
                    <span>{pred.class_name}</span>
                    <span style={styles.confidence}>
                      {(pred.confidence * 100).toFixed(2)}%
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

// Styles inline (à adapter selon votre design system)
const styles = {
  container: {
    maxWidth: '600px',
    margin: '0 auto',
    padding: '20px',
    fontFamily: 'system-ui, -apple-system, sans-serif',
  } as React.CSSProperties,
  title: {
    textAlign: 'center' as const,
    color: '#333',
    marginBottom: '20px',
  } as React.CSSProperties,
  alert: {
    backgroundColor: '#fff3cd',
    border: '1px solid #ffc107',
    borderRadius: '4px',
    padding: '12px',
    marginBottom: '20px',
    color: '#856404',
  } as React.CSSProperties,
  uploadSection: {
    marginBottom: '20px',
  } as React.CSSProperties,
  fileInput: {
    width: '100%',
    padding: '10px',
    border: '2px dashed #ccc',
    borderRadius: '4px',
    cursor: 'pointer',
  } as React.CSSProperties,
  previewSection: {
    textAlign: 'center' as const,
    marginBottom: '20px',
  } as React.CSSProperties,
  previewImage: {
    maxWidth: '100%',
    maxHeight: '400px',
    borderRadius: '8px',
    boxShadow: '0 2px 8px rgba(0,0,0,0.1)',
  } as React.CSSProperties,
  buttonGroup: {
    display: 'flex',
    gap: '10px',
    marginBottom: '20px',
  } as React.CSSProperties,
  button: {
    flex: 1,
    padding: '12px 24px',
    border: 'none',
    borderRadius: '4px',
    fontSize: '16px',
    cursor: 'pointer',
    transition: 'all 0.2s',
  } as React.CSSProperties,
  primaryButton: {
    backgroundColor: '#007bff',
    color: 'white',
  } as React.CSSProperties,
  secondaryButton: {
    backgroundColor: '#6c757d',
    color: 'white',
  } as React.CSSProperties,
  disabledButton: {
    opacity: 0.5,
    cursor: 'not-allowed',
  } as React.CSSProperties,
  error: {
    backgroundColor: '#f8d7da',
    border: '1px solid #f5c6cb',
    borderRadius: '4px',
    padding: '12px',
    color: '#721c24',
    marginBottom: '20px',
  } as React.CSSProperties,
  results: {
    backgroundColor: '#f8f9fa',
    borderRadius: '8px',
    padding: '20px',
  } as React.CSSProperties,
  resultsTitle: {
    marginTop: 0,
    marginBottom: '15px',
    color: '#333',
  } as React.CSSProperties,
  mainResult: {
    backgroundColor: 'white',
    borderRadius: '4px',
    padding: '15px',
    marginBottom: '15px',
  } as React.CSSProperties,
  resultRow: {
    display: 'flex',
    justifyContent: 'space-between',
    padding: '8px 0',
    borderBottom: '1px solid #eee',
  } as React.CSSProperties,
  resultValue: {
    color: '#007bff',
    fontWeight: 600,
  } as React.CSSProperties,
  topPredictions: {
    backgroundColor: 'white',
    borderRadius: '4px',
    padding: '15px',
  } as React.CSSProperties,
  topPredictionsTitle: {
    marginTop: 0,
    marginBottom: '10px',
    fontSize: '16px',
  } as React.CSSProperties,
  predictionList: {
    listStyle: 'none',
    padding: 0,
    margin: 0,
  } as React.CSSProperties,
  predictionItem: {
    display: 'flex',
    justifyContent: 'space-between',
    padding: '8px 0',
    borderBottom: '1px solid #eee',
  } as React.CSSProperties,
  confidence: {
    color: '#6c757d',
    fontSize: '14px',
  } as React.CSSProperties,
};
