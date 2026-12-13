"""
Reporte de drift de datos con Evidently: referencia vs lotes "actuales".

Genera tres reportes HTML, y un resumen con los tres:

  - drift_control.html:    filas del dataset historico apartadas y SIN cambios.
                           No deberia detectar drift (descarta falsas alarmas).
  - drift_produccion.html: el lote de produccion real del proyecto
                           (data/production/customer_churn_current.csv).
                           Es el analisis principal.
  - drift_simulado.html:   un lote con cambios controlados en tenure,
                           MonthlyCharges y Contract. Se sabe de antemano que
                           hay drift: sirve para verificar que el detector anda.

Uso (desde la raiz del proyecto, con el dataset historico bajado por DVC):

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
    resumen["comparativo"] = _comparativo(referencia, actual, resumen["columnas"])
    return resumen


def _comparativo(referencia: pd.DataFrame, actual: pd.DataFrame, columnas: dict) -> dict:
    """Valores concretos (media o proporciones) de las variables con drift, referencia vs actual."""
    comp: dict = {}
    for col, info in columnas.items():
        if not info["drift"]:
            continue
        if info["tipo"] == "num":
            comp[col] = {"media_referencia": round(float(referencia[col].mean()), 2),
                         "media_actual": round(float(actual[col].mean()), 2)}
        else:
            ref = referencia[col].value_counts(normalize=True).round(3)
            act = actual[col].value_counts(normalize=True).round(3)
            comp[col] = {cat: {"referencia": float(ref.get(cat, 0.0)), "actual": float(act.get(cat, 0.0))}
                         for cat in sorted(set(ref.index) | set(act.index))}
    return comp


def _tabla_md(resumen: dict) -> str:
    filas = ["| Variable | Tipo | Test | Puntaje | Umbral | Drift |", "|---|---|---|---|---|---|"]
    # Primero las que tienen drift.
    for col, i in sorted(resumen["columnas"].items(), key=lambda kv: (not kv[1]["drift"], kv[0])):
        filas.append(
            f"| {col} | {i['tipo']} | {i['test_estadistico']} | {i['puntaje']} | {i['umbral']} | "
            f"{'**SI**' if i['drift'] else 'no'} |"
        )
    return "\n".join(filas)


def _comparativo_md(resumen: dict) -> list[str]:
    if not resumen["comparativo"]:
        return []
    out = ["", "Valores concretos de las variables con drift (referencia vs actual):", ""]
    for col, v in resumen["comparativo"].items():
        if "media_referencia" in v:
            out.append(f"- `{col}`: media {v['media_referencia']} -> {v['media_actual']}")
        else:
            partes = ", ".join(f"{c} {d['referencia']:.1%} -> {d['actual']:.1%}" for c, d in v.items())
            out.append(f"- `{col}`: {partes}")
    return out


def _seccion_md(titulo: str, descripcion: str, resumen: dict) -> list[str]:
    return [
        f"## {titulo}", "", descripcion, "",
        f"Filas del lote: {resumen['filas_actual']}. Columnas con drift: {resumen['columnas_con_drift']} de "
        f"{resumen['columnas_analizadas']} ({resumen['porcentaje_columnas_con_drift']} %). "
        f"Drift del dataset: {'SI' if resumen['drift_del_dataset'] else 'no'}.",
        "", _tabla_md(resumen), *_comparativo_md(resumen), "",
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/raw/customer_churn_historical.csv", help="dataset historico (referencia)")
    p.add_argument("--produccion", default="data/production/customer_churn_current.csv",
                   help="lote de produccion real; si no existe, se omite ese reporte")
    p.add_argument("--output", default="reports/drift")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    salida = Path(a.output)
    salida.mkdir(parents=True, exist_ok=True)

    datos = preparar(pd.read_csv(a.input))
    referencia, control, base_sim = dividir(datos, seed=a.seed)
    simulado, parametros = simular_drift(base_sim, seed=a.seed)

    resumen: dict = {"parametros_simulacion": parametros, "archivo_produccion": None}
    resumen["control"] = _correr("drift_control", referencia, control, salida)

    ruta_prod = Path(a.produccion)
    if ruta_prod.exists():
        resumen["archivo_produccion"] = str(ruta_prod)
        resumen["produccion"] = _correr("drift_produccion", referencia, preparar(pd.read_csv(ruta_prod)), salida)
    else:
        print(f"AVISO: no se encontro {ruta_prod}; se omite el reporte de produccion real.")
    resumen["simulado"] = _correr("drift_simulado", referencia, simulado, salida)

    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Resumen del reporte de drift", "",
        f"Referencia: {resumen['control']['filas_referencia']} filas del dataset historico (semilla {a.seed}).", "",
    ]
    md += _seccion_md("Lote de control (sin cambios)",
                      "Filas del historico apartadas, sin modificar. No deberia haber drift.", resumen["control"])
    if "produccion" in resumen:
        md += _seccion_md("Lote de produccion real",
                          f"Archivo `{resumen['archivo_produccion']}`. Es el analisis principal.", resumen["produccion"])
    md += _seccion_md(
        "Lote simulado (cambios controlados)",
        f"`tenure` x{parametros['factor_tenure']}, `MonthlyCharges` x{parametros['factor_cargos_mensuales']}, "
        f"contratos `Month-to-month` de {parametros['share_month_to_month_antes']:.0%} a "
        f"{parametros['share_month_to_month_despues']:.0%}, `TotalCharges` recalculado. "
        "Se sabe de antemano que hay drift: verifica que el detector funciona.",
        resumen["simulado"],
    )
    md += ["## Decision sugerida", "",
           "El script solo informa: no reentrena ni reemplaza el modelo. Ver `docs/drift.md`.", ""]
    (salida / "resumen.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))
    print(f"\nArchivos generados en: {salida.resolve()}")


if __name__ == "__main__":
    main()
