# Kubernetes Deployment

Deploy LMDistill on Kubernetes for production scale.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Kubernetes Cluster                       │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │                    Ingress                            │   │
│  │              (nginx/traefik/istio)                   │   │
│  └─────────────────────────┬────────────────────────────┘   │
│                            │                                 │
│  ┌─────────────────────────▼────────────────────────────┐   │
│  │                Service: lmdistill                     │   │
│  └─────────────────────────┬────────────────────────────┘   │
│                            │                                 │
│       ┌────────────────────┼────────────────────┐           │
│       │                    │                    │           │
│  ┌────▼────┐         ┌─────▼────┐         ┌────▼────┐      │
│  │ Proxy   │         │ Proxy    │         │ Proxy   │      │
│  │ Pod 1   │         │ Pod 2    │         │ Pod 3   │      │
│  └─────────┘         └──────────┘         └─────────┘      │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │                Worker Deployment                      │   │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐ │   │
│  │  │Cluster  │  │ Judge   │  │Finetune │  │Snapshot │ │   │
│  │  │ Pod     │  │ Pod     │  │ Pod     │  │ Pod     │ │   │
│  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘ │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │    PersistentVolumeClaim: lmdistill-data             │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Namespace

```yaml
# namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: lmdistill
```

### Secrets

```yaml
# secrets.yaml
apiVersion: v1
kind: Secret
metadata:
  name: lmdistill-secrets
  namespace: lmdistill
type: Opaque
stringData:
  openai-api-key: "sk-..."
  anthropic-api-key: "sk-ant-..."
```

### ConfigMap

```yaml
# configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: lmdistill-config
  namespace: lmdistill
data:
  config.yaml: |
    server:
      bind: "0.0.0.0:8000"
    storage:
      metadata_path: "/data/metadata"
      observations_path: "/data/observations"
    routing:
      enabled: true
      similarity_threshold: 0.85
    tenants:
      default:
        mode: production
        routing_enabled: true
```

### Persistent Volume

```yaml
# pvc.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: lmdistill-data
  namespace: lmdistill
spec:
  accessModes:
    - ReadWriteMany  # For shared access between pods
  storageClassName: standard  # Adjust for your cluster
  resources:
    requests:
      storage: 100Gi
```

### Proxy Deployment

```yaml
# proxy-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmdistill-proxy
  namespace: lmdistill
spec:
  replicas: 3
  selector:
    matchLabels:
      app: lmdistill
      component: proxy
  template:
    metadata:
      labels:
        app: lmdistill
        component: proxy
    spec:
      containers:
        - name: proxy
          image: ghcr.io/goodput-dev/lmdistill:latest
          args: ["proxy", "--bind", "0.0.0.0:8000"]
          ports:
            - containerPort: 8000
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmdistill-secrets
                  key: openai-api-key
            - name: ANTHROPIC_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmdistill-secrets
                  key: anthropic-api-key
            - name: RUST_LOG
              value: "info"
          volumeMounts:
            - name: config
              mountPath: /etc/lmdistill
            - name: data
              mountPath: /data
          resources:
            requests:
              cpu: "500m"
              memory: "1Gi"
            limits:
              cpu: "2"
              memory: "4Gi"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 10
            periodSeconds: 30
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
      volumes:
        - name: config
          configMap:
            name: lmdistill-config
        - name: data
          persistentVolumeClaim:
            claimName: lmdistill-data
```

### Worker Deployment

```yaml
# worker-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lmdistill-worker
  namespace: lmdistill
spec:
  replicas: 2
  selector:
    matchLabels:
      app: lmdistill
      component: worker
  template:
    metadata:
      labels:
        app: lmdistill
        component: worker
    spec:
      containers:
        - name: worker
          image: ghcr.io/goodput-dev/lmdistill:latest
          args: ["worker", "--worker-type", "all", "--proxy", "lmdistill-proxy:8000"]
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: lmdistill-secrets
                  key: openai-api-key
          volumeMounts:
            - name: data
              mountPath: /data
          resources:
            requests:
              cpu: "500m"
              memory: "2Gi"
            limits:
              cpu: "2"
              memory: "8Gi"
      volumes:
        - name: data
          persistentVolumeClaim:
            claimName: lmdistill-data
```

### Service

```yaml
# service.yaml
apiVersion: v1
kind: Service
metadata:
  name: lmdistill-proxy
  namespace: lmdistill
spec:
  selector:
    app: lmdistill
    component: proxy
  ports:
    - port: 8000
      targetPort: 8000
  type: ClusterIP
```

### Ingress

```yaml
# ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: lmdistill
  namespace: lmdistill
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: "10m"
    nginx.ingress.kubernetes.io/proxy-read-timeout: "120"
spec:
  ingressClassName: nginx
  tls:
    - hosts:
        - api.example.com
      secretName: lmdistill-tls
  rules:
    - host: api.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: lmdistill-proxy
                port:
                  number: 8000
```

## Apply All Resources

```bash
kubectl apply -f namespace.yaml
kubectl apply -f secrets.yaml
kubectl apply -f configmap.yaml
kubectl apply -f pvc.yaml
kubectl apply -f proxy-deployment.yaml
kubectl apply -f worker-deployment.yaml
kubectl apply -f service.yaml
kubectl apply -f ingress.yaml
```

## Helm Chart

### values.yaml

```yaml
# values.yaml
replicaCount:
  proxy: 3
  worker: 2

image:
  repository: lmdistill/lmdistill
  tag: latest
  pullPolicy: IfNotPresent

config:
  routing:
    enabled: true
    similarityThreshold: 0.85
  tenants:
    default:
      mode: production

secrets:
  openaiApiKey: ""  # Set via --set or external secret
  anthropicApiKey: ""

persistence:
  enabled: true
  storageClass: standard
  size: 100Gi

resources:
  proxy:
    requests:
      cpu: 500m
      memory: 1Gi
    limits:
      cpu: 2
      memory: 4Gi
  worker:
    requests:
      cpu: 500m
      memory: 2Gi
    limits:
      cpu: 2
      memory: 8Gi

ingress:
  enabled: true
  className: nginx
  hosts:
    - host: api.example.com
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: lmdistill-tls
      hosts:
        - api.example.com

serviceMonitor:
  enabled: true
  interval: 30s
```

### Install

```bash
helm install lmdistill ./helm/lmdistill \
  --namespace lmdistill \
  --create-namespace \
  --set secrets.openaiApiKey="sk-..."
```

## Horizontal Pod Autoscaler

```yaml
# hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: lmdistill-proxy
  namespace: lmdistill
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: lmdistill-proxy
  minReplicas: 2
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
```

## Service Monitor (Prometheus)

```yaml
# servicemonitor.yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: lmdistill
  namespace: lmdistill
spec:
  selector:
    matchLabels:
      app: lmdistill
  endpoints:
    - port: http
      path: /metrics
      interval: 30s
```

## Network Policies

```yaml
# network-policy.yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: lmdistill-proxy
  namespace: lmdistill
spec:
  podSelector:
    matchLabels:
      component: proxy
  policyTypes:
    - Ingress
    - Egress
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              name: ingress-nginx
      ports:
        - port: 8000
  egress:
    - to:
        - ipBlock:
            cidr: 0.0.0.0/0
      ports:
        - port: 443  # HTTPS to providers
```

## Pod Disruption Budget

```yaml
# pdb.yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: lmdistill-proxy
  namespace: lmdistill
spec:
  minAvailable: 2
  selector:
    matchLabels:
      app: lmdistill
      component: proxy
```

## Operations

### View Logs

```bash
# All proxy logs
kubectl logs -n lmdistill -l component=proxy -f

# Specific pod
kubectl logs -n lmdistill lmdistill-proxy-abc123 -f
```

### Execute Commands

```bash
# List clusters
kubectl exec -n lmdistill deploy/lmdistill-proxy -- \
  lmdistill cluster list --tenant default

# Trigger clustering
kubectl exec -n lmdistill deploy/lmdistill-worker -- \
  lmdistill cluster analyze --tenant default
```

### Rollout

```bash
# Update image
kubectl set image deployment/lmdistill-proxy \
  proxy=lmdistill/lmdistill:v1.2.0 \
  -n lmdistill

# Check status
kubectl rollout status deployment/lmdistill-proxy -n lmdistill

# Rollback
kubectl rollout undo deployment/lmdistill-proxy -n lmdistill
```

### Scaling

```bash
# Manual scale
kubectl scale deployment/lmdistill-proxy --replicas=5 -n lmdistill

# Check HPA
kubectl get hpa -n lmdistill
```

## Troubleshooting

### Pod Not Starting

```bash
kubectl describe pod -n lmdistill <pod-name>
kubectl logs -n lmdistill <pod-name> --previous
```

### Storage Issues

```bash
kubectl get pvc -n lmdistill
kubectl describe pvc lmdistill-data -n lmdistill
```

### Network Issues

```bash
# Test service
kubectl run test --rm -it --image=curlimages/curl -- \
  curl http://lmdistill-proxy.lmdistill:8000/health
```

## Next Steps

- [Production](production.md): Best practices
- [Metrics](../reference/metrics.md): Monitoring setup
