"""Tests de GET /metrics (metricas para Prometheus)."""

import re

from tests.test_api import CLIENTE_VALIDO


def _valor(texto: str, metrica: str) -> float:
    """Valor de una serie exacta (con sus etiquetas) o 0.0 si todavia no existe."""
    m = re.search(rf"^{re.escape(metrica)} ([0-9.eE+-]+)$", texto, re.MULTILINE)
    return float(m.group(1)) if m else 0.0


def testeo_metrics_responde_en_formato_prometheus_con_modelo_cargado(cliente_api):
    r = cliente_api.get("/metrics")

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "churn_model_loaded 1.0" in r.text


def testeo_predict_incrementa_contadores_de_requests_y_predicciones(cliente_api):
    antes = cliente_api.get("/metrics").text
    serie_http = 'http_requests_total{method="POST",path="/predict",status="200"}'
    pred_antes = sum(float(v) for v in re.findall(r"^churn_predictions_total\{.*\} ([0-9.eE+-]+)$", antes, re.MULTILINE))

    assert cliente_api.post("/predict", json=CLIENTE_VALIDO).status_code == 200

    despues = cliente_api.get("/metrics").text
    pred_despues = sum(float(v) for v in re.findall(r"^churn_predictions_total\{.*\} ([0-9.eE+-]+)$", despues, re.MULTILINE))
    assert _valor(despues, serie_http) == _valor(antes, serie_http) + 1
    assert pred_despues == pred_antes + 1
    assert "churn_inference_duration_seconds_count" in despues
    assert 'http_request_duration_seconds_bucket{le="0.5",method="POST",path="/predict"}' in despues


def testeo_los_errores_de_validacion_se_cuentan_como_422(cliente_api):
    serie = 'http_requests_total{method="POST",path="/predict",status="422"}'
    antes = _valor(cliente_api.get("/metrics").text, serie)

    assert cliente_api.post("/predict", json={}).status_code == 422

    assert _valor(cliente_api.get("/metrics").text, serie) == antes + 1


def testeo_una_ruta_inexistente_no_crea_una_serie_por_url(cliente_api):
    cliente_api.get("/esta-ruta-no-existe-abc123")

    texto = cliente_api.get("/metrics").text
    assert 'path="unmatched"' in texto
    assert "esta-ruta-no-existe-abc123" not in texto


def testeo_las_metricas_no_contienen_datos_del_cliente_ni_request_id(cliente_api):
    cliente_api.post("/predict", json=CLIENTE_VALIDO, headers={"X-Request-ID": "trace-metricas-1"})

    texto = cliente_api.get("/metrics").text
    assert "trace-metricas-1" not in texto
    assert CLIENTE_VALIDO["customerID"] not in texto
    assert "Electronic check" not in texto


def testeo_metrics_publica_la_trazabilidad_del_modelo(cliente_api):
    texto = cliente_api.get("/metrics").text

    assert re.search(r'^churn_model_info\{.*model_name="[^"]+".*\} 1\.0$', texto, re.MULTILINE)


def testeo_metrics_marca_modelo_no_cargado_en_cero(cliente_api, monkeypatch):
    from app.main import estado

    monkeypatch.setitem(estado, "modelo", None)

    r = cliente_api.get("/metrics")

    assert r.status_code == 200
    assert "churn_model_loaded 0.0" in r.text


def testeo_metrics_no_ensucia_los_logs_en_nivel_info(cliente_api, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        cliente_api.get("/metrics")

    assert not [r for r in caplog.records if getattr(r, "path", None) == "/metrics"]
