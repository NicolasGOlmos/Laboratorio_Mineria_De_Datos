"""
Metricas Prometheus de la API.

Se exponen en GET /metrics en el formato de texto de Prometheus. Reglas:
  - Las etiquetas (labels) usan la PLANTILLA de la ruta ("/predict"), nunca
    la URL cruda, y "unmatched" para rutas que no existen. Asi un escaneo
    de URLs al azar no genera series infinitas.
  - Nunca se usan como etiqueta datos del cliente ni request_id.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Buckets en segundos: la inferencia anda en el orden de los 10 ms, asi que
# hay detalle fino abajo y margen hasta 5 s para detectar degradaciones.
_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Requests HTTP atendidos, por metodo, ruta y codigo de estado.",
    ["method", "path", "status"],
)

HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Latencia de los requests HTTP en segundos.",
    ["method", "path"],
    buckets=_BUCKETS,
)

PREDICTIONS = Counter(
    "churn_predictions_total",
    "Predicciones entregadas, por clase predicha y nivel de riesgo.",
    ["prediction", "risk_level"],
)

INFERENCE_LATENCY = Histogram(
    "churn_inference_duration_seconds",
    "Tiempo del pipeline de inferencia (sin contar red ni validacion).",
    buckets=_BUCKETS,
)

MODEL_LOADED = Gauge(
    "churn_model_loaded",
    "1 si el modelo esta cargado y la API puede predecir; 0 si esta degradada.",
)

MODEL_INFO = Gauge(
    "churn_model_info",
    "Informacion de trazabilidad del servicio (el valor siempre es 1).",
    ["model_name", "model_version", "run_id", "git_commit", "dataset_version"],
)


def registrar_modelo_cargado(
    model_name: str,
    model_version: str,
    run_id: str | None,
    git_commit: str | None,
    dataset_version: str | None,
) -> None:
    """Publica la version del modelo/commit/dataset que esta corriendo."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(
        model_name=model_name,
        model_version=str(model_version),
        run_id=run_id or "desconocido",
        git_commit=git_commit or "desconocido",
        dataset_version=dataset_version or "desconocido",
    ).set(1)
