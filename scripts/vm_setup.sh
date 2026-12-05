#!/usr/bin/env bash
# One-shot setup of the hosted live-replay deployment on a fresh Ubuntu 22.04/24.04 VM.
#   curl -fsSL https://raw.githubusercontent.com/Quttoshi/nvda-21I-2525/main/scripts/vm_setup.sh | bash
# Installs Docker Engine + Compose plugin, clones the repo, creates .env with the API
# placeholders (if absent) and starts the stack. Containers restart automatically on reboot.
set -euo pipefail
REPO_URL="${REPO_URL:-https://github.com/Quttoshi/nvda-21I-2525.git}"
DIR="${DIR:-$HOME/nvda-21I-2525}"

if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl git
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo systemctl enable --now docker
fi

# 2 GB swap as headroom for the 5-container stack on a 4 GB VM
if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

if [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only; else git clone "$REPO_URL" "$DIR"; fi
cd "$DIR"
if [ ! -f .env ]; then
  cp .env.example .env
  sed -i "s/^GRAFANA_ADMIN_PASSWORD=.*/GRAFANA_ADMIN_PASSWORD=$(openssl rand -hex 12)/" .env
  chmod 600 .env
  echo "Created .env with API placeholders. Add SLACK_WEBHOOK_URL with: nano $DIR/.env"
fi

sudo docker compose up --build -d
echo "Waiting for the service..."
for _ in $(seq 1 60); do curl -fsS localhost:8000/ready >/dev/null 2>&1 && break; sleep 5; done
curl -s localhost:8000/health; echo
curl -s localhost:8000/agent/status; echo
IP=$(curl -fsS https://api.ipify.org || echo "<vm-public-ip>")
echo "Student API : http://$IP:8000   (/health /ready /prediction/latest /agent/status /metrics)"
echo "Grafana     : http://$IP:3000/d/nvda-ops   (anonymous read-only)"
