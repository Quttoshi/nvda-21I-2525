# Kubernetes / Minikube deployment (bonus)

| Object | Purpose |
|---|---|
| `nvda-agent` Deployment | the autonomous agent. **Exactly 1 replica**, `Recreate` strategy, persistent `/state` and `/evidence`. Several agents would race to submit the same event, so this one never scales |
| `nvda-api` Deployment | stateless read API, always offline, so it is safe to scale |
| `nvda-api` HPA | scales `nvda-api` from 1 to 4 pods at 50% CPU |
| Probes | startup (`/health`, covers the first training run), liveness (`/health`), readiness (`/ready`, which returns 503 until a model is loaded) |
| `nvda-secrets` Secret | `MARKET_API_TOKEN`, `SLACK_WEBHOOK_URL`. Created from the command line and never committed |

Both deployments use the published image `ghcr.io/quttoshi/nvda-21i-2525:latest`. If `/data/nvda.csv` is missing, the entrypoint restores the dataset from the DVC cache packaged in the image.

## Run
```bash
minikube start --driver=docker --cpus=2 --memory=3072
minikube addons enable metrics-server

kubectl apply -f k8s/00-namespace.yaml -f k8s/01-configmap.yaml -f k8s/02-storage.yaml \
              -f k8s/10-agent.yaml -f k8s/20-api.yaml
kubectl -n nvda rollout status deploy/nvda-agent --timeout=300s
kubectl -n nvda rollout status deploy/nvda-api --timeout=300s
kubectl -n nvda get pods,svc,hpa,pvc
```

Health checks from the host:
```bash
kubectl -n nvda port-forward svc/nvda-agent 8080:8000 &
curl localhost:8080/health
curl localhost:8080/ready
curl localhost:8080/agent/status
```

## Scaling demo
```bash
kubectl -n nvda scale deploy/nvda-api --replicas=3      # manual scale-out
kubectl -n nvda get pods -l role=api -w
kubectl apply -f k8s/90-loadgen.yaml                    # HPA scale-out under load
kubectl -n nvda get hpa nvda-api -w                     # replicas go up, then back down after the job
kubectl -n nvda delete job nvda-loadgen
```

## Self-healing / probe demo
```bash
kubectl -n nvda delete pod -l role=agent                 # Deployment recreates it; PVC keeps models/receipts
kubectl -n nvda get pods -l role=agent -w
```

## Replay mode on Kubernetes (optional; Docker Compose is the primary deployment)
```bash
kubectl -n nvda create secret generic nvda-secrets \
  --from-literal=MARKET_API_TOKEN='<token>' --from-literal=SLACK_WEBHOOK_URL='<webhook>'
kubectl -n nvda patch configmap nvda-config --type merge \
  -p '{"data":{"DATA_MODE":"replay","MARKET_API_URL":"<url>","SESSION_ID":"<session>"}}'
kubectl -n nvda rollout restart deploy/nvda-agent
```
Don't run Compose replay and Kubernetes replay at the same time. Each would have its own agent, and both would submit for the same events.

## Cleanup
```bash
kubectl delete namespace nvda
minikube stop
```
