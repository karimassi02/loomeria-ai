#!/bin/bash
set -euo pipefail

APP_NAME="loomeria-ai"
COMPOSE_FILE="docker-compose.prod.yml"

RED="\033[0;31m"
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
BLUE="\033[0;34m"
NC="\033[0m"

info()    { echo -e "[INFO] $*"; }
success() { echo -e "[OK] $*"; }
warn()    { echo -e "[WARN] $*"; }
die()     { echo -e "[ERROR] $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo -e "╔══════════════════════════════════════════════════════════════╗"
echo -e "║              LOOMERIA AI - Deploy                            ║"
echo -e "╚══════════════════════════════════════════════════════════════╝"
echo ""

info "Répertoire: $SCRIPT_DIR"

check_health() {
  local max=30 i=0
  info "Health check..."
  while [ $i -lt $max ]; do
    if curl -sf http://localhost:8001/health > /dev/null 2>&1; then
      success "API répondante sur :8001"; return 0
    fi
    sleep 2; i=$((i+1))
  done
  warn "Health check timeout — docker logs $APP_NAME"
  return 1
}

info "Build..."
docker compose -f "$COMPOSE_FILE" build

info "Redémarrage..."
docker compose -f "$COMPOSE_FILE" up -d --force-recreate
success "Container démarré"

check_health

echo ""
success "Déploiement terminé !"
echo "  Interne : http://loomeria-ai:8000"
echo "  Externe : http://$(hostname -I | awk '{print $1}'):8001"
echo "  Logs    : docker logs -f $APP_NAME"
