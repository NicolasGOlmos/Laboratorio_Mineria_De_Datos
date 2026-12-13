# Observabilidad: logs, health y metricas

La observabilidad del servicio tiene tres capas que se complementan:

| Capa | Para que sirve | Donde esta |
|---|---|---|
| Logs JSON con `request_id` | Reconstruir que paso en UNA peticion | `docker compose logs api` |
| `/health` (readiness) | Saber si el servicio PUEDE predecir ahora | `GET /health`, healthcheck de Docker |
| Metricas Prometheus + Grafana | Ver tendencias: trafico, errores, latencia | `GET /metrics`, dashboard de Grafana |

## Arquitectura de monitoreo

    API (GET /metrics)  <--scrape cada 15 s--  Prometheus  <--consultas--  Grafana
                                                   |
                                          reglas de alerta (alerts.yml)

Los tres corren como servicios en el mismo `docker-compose.yml`. Archivos:

- `monitoring/prometheus.yml`: a quien consultar y cada cuanto.
- `monitoring/alerts.yml`: reglas de alerta.
- `monitoring/grafana/provisioning/`: datasource y carga automatica del dashboard.
- `monitoring/grafana/dashboards/churn-api.json`: dashboard "Churn API - operacion".

## Metricas que expone la API

| Metrica | Tipo | Que mide |
|---|---|---|
| `http_requests_total{method,path,status}` | contador | Requests por ruta y codigo HTTP |
| `http_request_duration_seconds{method,path}` | histograma | Latencia de cada request |
| `churn_predictions_total{prediction,risk_level}` | contador | Predicciones entregadas |
| `churn_inference_duration_seconds` | histograma | Tiempo del pipeline del modelo |
| `churn_model_loaded` | gauge | 1 = modelo cargado, 0 = degradado |
| `churn_model_info{...}` | gauge | Version del modelo, run, commit y dataset en produccion |

Criterios de diseno:

- Las etiquetas usan la plantilla de la ruta (`/predict`), y `unmatched` para rutas que no existen: un escaneo de URLs no crea series infinitas.
- No se usan como etiqueta datos del cliente ni el `request_id`. Hay tests que lo verifican.
- Los sondeos a `/health` y `/metrics` se registran en los logs solo a nivel DEBUG para no tapar eventos importantes.

## Como detectar los tres problemas pedidos

### 1. Servicio caido

- Docker: `docker compose ps` muestra `unhealthy` o `Exited`. El healthcheck usa `/health`, que devuelve 503 si no hay modelo.
- Prometheus: `up{job="churn-api"} == 0`. Alerta **ApiCaida** (1 minuto).
- Modelo no cargado pero proceso vivo: `churn_model_loaded == 0`. Alerta **ModeloNoCargado**.
- Grafana: paneles "API" y "Modelo" en rojo.

### 2. Errores HTTP

- Grafana: "Requests por segundo segun codigo HTTP" y "% errores 5xx".
- Prometheus: `sum by (status) (rate(http_requests_total[5m]))`. Alerta **ErroresServidorAltos** (> 5 % durante 5 minutos).
- Logs: `docker compose logs api | grep request_finished | grep -E '"status_code": (4|5)[0-9]{2}'`. El `request_id` de la respuesta permite ir directo al detalle tecnico del error.

### 3. Latencia

- Grafana: "Latencia de /predict (p50, p95, p99)" y "Tiempo de inferencia del modelo".
- Prometheus: `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{path="/predict"}[5m])))`. Alerta **LatenciaPredictAlta** (p95 > 500 ms durante 5 minutos).
- Cada respuesta trae el header `X-Process-Time-Ms` y cada `request_finished` registra `latency_ms`.

## Acceso

Prometheus y Grafana publican su puerto solo en `127.0.0.1` del host: no quedan expuestos a internet y no hace falta abrir nada en el firewall de la nube.

**En tu maquina (desarrollo):**

- Grafana: http://localhost:3000 (usuario `admin`, contrasena = `GRAFANA_ADMIN_PASSWORD` del `.env`).
- Prometheus: http://localhost:9090

**En el servidor Linux, por tunel SSH** (desde tu computadora):

    ssh -i <clave.pem> -L 3000:localhost:3000 -L 9090:localhost:9090 azureuser@<IP-DEL-SERVIDOR>

y mientras la sesion este abierta, usar las mismas URLs `localhost` en el navegador de tu computadora.

## Puesta en marcha en el servidor

1. En el `.env` del servidor agregar `GRAFANA_ADMIN_PASSWORD=<contrasena>` y actualizar `API_IMAGE` a un tag que ya incluya `/metrics` (publicado por el pipeline).
2. `git pull` en el directorio del proyecto (trae `docker-compose.yml` y `monitoring/`).
3. `docker compose pull && docker compose up -d --no-build`
4. `docker compose ps`: deben figurar `api` (healthy), `prometheus` y `grafana`.
5. Por el tunel, abrir `http://localhost:9090/targets`: el target `churn-api` debe estar UP.

Si la imagen de la API es anterior a las metricas, `/metrics` responde 404 y Prometheus mostrara el target como DOWN (y disparara ApiCaida).

## Limitaciones

- Sin Alertmanager: las alertas se ven en Prometheus y Grafana, pero no envian correos ni mensajes.
- Retencion de 7 dias de metricas, en un volumen local de Docker (se pierde si se borra el volumen).
- `/metrics` esta en el mismo puerto publico que la API: queda protegido por el firewall de la nube y no contiene datos de clientes.
- Un solo servidor y una sola instancia de la API; sin HTTPS.
- Estas metricas miden la salud del SERVICIO. La salud del MODELO (drift de datos) se analiza aparte con Evidently.
