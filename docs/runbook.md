# Runbook operativo

Comandos para operar la API en el servidor. Se ejecutan dentro del
directorio del proyecto (`~/churn`), donde estan `docker-compose.yml`
y `.env`.

## Operacion basica

| Tarea | Comando |
|---|---|
| Levantar el servicio | `docker compose up -d --no-build` |
| Ver estado | `docker compose ps` |
| Ver logs (ultimas lineas) | `docker compose logs api --tail 50` |
| Seguir logs en vivo | `docker compose logs -f api` |
| Reiniciar | `docker compose restart api` |
| Detener y quitar el contenedor | `docker compose down` |
| Actualizar a una imagen nueva | `docker compose pull && docker compose up -d --no-build` |

Para actualizar, primero cambiar el tag de `API_IMAGE` en el `.env`
(ver `docs/despliegue.md`).

## Como detectar problemas

### Servicio caido

- `docker compose ps`: el servicio debe figurar `Up ... (healthy)`.
  `unhealthy` significa que `/health` responde 503 (modelo no cargado)
  o no responde. `Exited` o ausente significa que el contenedor no corre.
- Chequeo puntual con codigo de salida (util en scripts o cron):

      curl -fsS http://localhost:8000/health > /dev/null && echo OK || echo CAIDO

  `curl -f` falla ante cualquier respuesta 4xx/5xx, incluido el 503 de
  un servicio degradado.
- Si `/health` responde 503 con `"status":"degraded"`, buscar la causa:

      docker compose logs api | grep model_load_failed

  Causas habituales: token de DagsHub vencido, `MODEL_NAME` o
  `MODEL_VERSION` inexistentes, o sin salida a internet (resolucion de
  nombres). Corregir el `.env` y reiniciar:
  `docker compose up -d --force-recreate`.

### Errores HTTP

Cada request deja un evento `request_finished` en JSON con
`status_code`. Listar errores de cliente (4xx) y de servidor (5xx):

    docker compose logs api | grep request_finished | grep -E '"status_code": (4|5)[0-9]{2}'

- 422: entrada invalida del cliente (esperable, es warning).
- 503: modelo no disponible.
- 500: fallo inesperado al predecir. La respuesta al cliente trae un
  mensaje generico y un `request_id`; el detalle tecnico esta solo en
  el log. Buscarlo con ese id:

      docker compose logs api | grep <request_id>

### Latencia

Cada respuesta incluye el header `X-Process-Time-Ms`, y cada
`request_finished` registra `latency_ms`. Las 5 peticiones mas lentas:

    docker compose logs api | grep request_finished | grep -o '"latency_ms": [0-9.]*' | cut -d' ' -f2 | sort -n | tail -5

El tiempo propio del modelo se registra en el evento `inference`
(`inference_ms`).

## Monitoreo con Prometheus y Grafana

Ademas de los logs, la API expone metricas en `/metrics`; Prometheus las
guarda y Grafana las grafica (detalle en `docs/observabilidad.md`).

| Que mirar | Donde |
|---|---|
| Dashboard "Churn API - operacion" | Grafana, `http://localhost:3000` (por tunel SSH en el servidor) |
| Alertas activas | Prometheus, `http://localhost:9090/alerts` |
| Estado del scrape de la API | Prometheus, `http://localhost:9090/targets` (debe decir UP) |

Consultas utiles en Prometheus (pestana Graph):

- Servicio caido: `up{job="churn-api"}` (0 = caido).
- Modelo cargado: `churn_model_loaded` (0 = degradado).
- Errores 5xx en %: `100 * sum(rate(http_requests_total{status=~"5.."}[5m])) / sum(rate(http_requests_total[5m]))`
- Latencia p95 de `/predict`: `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{path="/predict"}[5m])))`

## Trazabilidad de una peticion

El `request_id` viaja en el header `X-Request-ID` de la respuesta, en
el body de `/predict` y en todos los logs de esa peticion:

    docker compose logs api | grep <request_id>

Se ven `request_started`, `inference` y `request_finished`. Los logs no
contienen datos personales del cliente.

## Version desplegada

`GET /health` informa que esta corriendo: `model_version`, `run_id`
(run de MLflow), `git_commit` (commit de la imagen) y
`dataset_version` (hash DVC del dataset de entrenamiento).

## Costos (Azure)

Detener la VM desde el portal (estado "Detenida (desasignada)") cuando
no se use; apagarla desde adentro no corta el cobro de computo.
