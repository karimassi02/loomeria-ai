"""
Script de démarrage pour l'API Loomeria AI
"""
import uvicorn
import sys
from pathlib import Path

# Ajoute le dossier backend au path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 DÉMARRAGE DE L'API LOOMERIA AI")
    print("=" * 60)
    print()
    print("📡 API disponible sur:")
    print("   • Local:  http://localhost:8000")
    print("   • Réseau: http://0.0.0.0:8000")
    print("📚 Documentation interactive: http://localhost:8000/docs")
    print("📊 Documentation alternative: http://localhost:8000/redoc")
    print("📄 Schéma OpenAPI: http://localhost:8000/openapi.json")
    print()
    print("🛑 Pour arrêter: CTRL+C")
    print("=" * 60)
    print()
    
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
