"""
Reporte de drift de datos con Evidently: referencia vs lote de produccion.

Genera dos reportes (HTML) y un resumen:
  - drift_control.html:   lote SIN cambios (no deberia detectar drift).
  - drift_simulado.html:  lote CON cambios controlados en tenure,
                          MonthlyCharges y Contract (si deberia detectarlo).
  - resumen.json / resumen.md: columnas con drift, test estadistico,
                          puntaje y la decision sugerida.

Uso (desde la raiz del proyecto, con el dataset bajado por DVC):

    pip install -r requirements-drift.txt
    python monitoring/drift/drift_report.py

Este script NO reentrena ni reemplaza el modelo: solo informa. La decision
de reentrenar la toma una persona (ver docs/drift.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

# Permite ejecutar el script directamente: python monitoring/drift/drift_report.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from monitoring.drift.simulacion import (  # noqa: E402
    COLUMNAS_CATEGORICAS,
    COLUMNAS_NUMERICAS,
    dividir,
    preparar,
    simular_drift,
)


def _correr(nombre: str, referencia: pd.DataFrame, actual: pd.DataFrame, salida: Path) -> dict:
    mapeo = ColumnMapping(
        numerical_features=COLUMNAS_NUMERICAS,
        categorical_features=COLUMNAS_CATEGORICAS,
    )
    reporte = Report(metrics=[DataDriftPreset()])
    reporte.run(reference_data=referencia, current_data=actual, column_mapping=mapeo)
    reporte.save_html(str(salida / f"{nombre}.html"))

    resumen: dict = {"filas_referencia": len(referencia), "filas_actual": len(actual), "columnas": {}}
    for metrica in reporte.as_dict()["metrics"]:
        resultado = metrica["result"]
        if "share_of_drifted_columns" in resultado:
            resumen["columnas_analizadas"] = resultado["number_of_columns"]
            resumen["columnas_con_drift"] = resultado["number_of_drifted_columns"]
            resumen["porcentaje_columnas_con_drift"] = round(resultado["share_of_drifted_columns"] * 100, 1)
            resumen["drift_del_dataset"] = bool(resultado["dataset_drift"])
        if "drift_by_columns" in resultado:
            for col, info in resultado["drift_by_columns"].items():
                resumen["columnas"][col] = {
                    "tipo": info["column_type"],
                    "test_estadistico": info["stattest_name"],
                    "puntaje": round(float(info["drift_score"]), 4),
                    "umbral": info["stattest_threshold"],
                    "drift": bool(info["drift_detected"]),
                }
    return resumen


def _tabla_md(resumen: dict) -> str:
    filas = ["| Variable | Tipo | Test | Puntaje | Umbral | Drift |", "|---|---|---|---|---|---|"]
    # Primero las que tienen drift.
    for col, i in sorted(resumen["columnas"].items(), key=lambda kv: (not kv[1]["drift"], kv[0])):
        filas.append(
            f"| {col} | {i['tipo']} | {i['test_estadistico']} | {i['puntaje']} | {i['umbral']} | "
            f"{'**SI**' if i['drift'] else 'no'} |"
        )
    return "\n".join(filas)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/raw/customer_churn_historical.csv")
    p.add_argument("--output", default="reports/drift")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    salida = Path(a.output)
    salida.mkdir(parents=True, exist_ok=True)

    datos = preparar(pd.read_csv(a.input))
    referencia, control, base_prod = dividir(datos, seed=a.seed)
    produccion, parametros = simular_drift(base_prod, seed=a.seed)

    res_control = _correr("drift_control", referencia, control, salida)
    res_sim = _correr("drift_simulado", referencia, produccion, salida)

    resumen = {"parametros_simulacion": parametros, "control": res_control, "simulado": res_sim}
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Resumen del reporte de drift",
        "",
        f"Referencia: {res_sim['filas_referencia']} filas. Lote de produccion simulado: {res_sim['filas_actual']} filas.",
        "",
        "## Cambios aplicados al lote simulado",
        "",
        f"- `tenure` multiplicado por {parametros['factor_tenure']}.",
        f"- `MonthlyCharges` multiplicado por {parametros['factor_cargos_mensuales']}.",
        f"- Contratos `Month-to-month`: de {parametros['share_month_to_month_antes']:.0%} a "
        f"{parametros['share_month_to_month_despues']:.0%}.",
        "- `TotalCharges` recalculado como `tenure * MonthlyCharges`.",
        "",
        "## Lote de control (sin cambios)",
        "",
        f"Columnas con drift: {res_control['columnas_con_drift']} de {res_control['columnas_analizadas']} "
        f"({res_control['porcentaje_columnas_con_drift']} %). Drift del dataset: "
        f"{'SI' if res_control['drift_del_dataset'] else 'no'}.",
        "",
        _tabla_md(res_control),
        "",
        "## Lote simulado (con cambios)",
        "",
        f"Columnas con drift: {res_sim['columnas_con_drift']} de {res_sim['columnas_analizadas']} "
        f"({res_sim['porcentaje_columnas_con_drift']} %). Drift del dataset: "
        f"{'SI' if res_sim['drift_del_dataset'] else 'no'}.",
        "",
        _tabla_md(res_sim),
        "",
        "## Decision sugerida",
        "",
        "El script solo informa: no reentrena ni reemplaza el modelo. Ver `docs/drift.md`.",
        "",
    ]
    (salida / "resumen.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))
    print(f"\nArchivos generados en: {salida.resolve()}")


if __name__ == "__main__":
    main()
