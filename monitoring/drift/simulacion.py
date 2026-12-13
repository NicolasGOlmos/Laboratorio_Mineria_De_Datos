"""
Preparacion de datos y simulacion de un lote de "produccion" con drift.

Solo usa pandas/numpy (sin Evidently) para poder testearse en el CI.

Idea: no hay un lote de produccion real, asi que se usa el dataset
historico dividido en tres partes DISJUNTAS (nunca se compara un dato
contra si mismo):

  - referencia: lo que "vio" el modelo (lo esperable).
  - control:    filas apartadas, SIN cambios. No deberia mostrar drift;
                sirve para comprobar que el reporte no da falsas alarmas.
  - produccion: filas apartadas CON cambios controlados (tenure mas bajo,
                cargos mas altos, mas contratos mes a mes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNAS_NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]
COLUMNAS_CATEGORICAS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
COLUMNAS_FEATURES = COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS

# Cambios aplicados al lote "produccion" (se registran en el resumen).
FACTOR_TENURE = 0.5          # clientes con la mitad de antiguedad
FACTOR_CARGOS = 1.25         # cargos mensuales 25 % mas altos
SHARE_MES_A_MES = 0.75       # 75 % de los contratos son "Month-to-month"


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Deja solo las features del modelo, con tipos consistentes.

    Se descartan customerID (identificador, dato personal) y Churn (en
    produccion todavia no se conoce la etiqueta).
    """
    faltan = [c for c in COLUMNAS_FEATURES if c not in df.columns]
    if faltan:
        raise ValueError(f"Al dataset le faltan columnas esperadas: {faltan}")
    out = df[COLUMNAS_FEATURES].copy()
    # En este dataset TotalCharges a veces viene como texto en blanco.
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce")
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    # SeniorCitizen es 0/1 pero es una categoria, no una cantidad.
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(str)
    return out.reset_index(drop=True)


def dividir(
    df: pd.DataFrame, seed: int = 42, prop_referencia: float = 0.6
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parte el dataset en referencia / control / base de produccion (disjuntas)."""
    if not 0.2 < prop_referencia < 0.9:
        raise ValueError("prop_referencia debe estar entre 0.2 y 0.9")
    rng = np.random.default_rng(seed)
    orden = rng.permutation(len(df))
    n_ref = int(len(df) * prop_referencia)
    n_resto = (len(df) - n_ref) // 2
    ref = df.iloc[orden[:n_ref]].reset_index(drop=True)
    control = df.iloc[orden[n_ref:n_ref + n_resto]].reset_index(drop=True)
    produccion = df.iloc[orden[n_ref + n_resto:n_ref + 2 * n_resto]].reset_index(drop=True)
    return ref, control, produccion


def simular_drift(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Aplica los cambios controlados y devuelve (lote, parametros usados)."""
    rng = np.random.default_rng(seed)
    out = df.copy()

    out["tenure"] = (out["tenure"] * FACTOR_TENURE).round().clip(lower=0).astype(int)
    out["MonthlyCharges"] = (out["MonthlyCharges"] * FACTOR_CARGOS).round(2)

    share_antes = float((out["Contract"] == "Month-to-month").mean())
    if share_antes < SHARE_MES_A_MES:
        # Probabilidad de que un contrato de 1 o 2 anios pase a mes a mes.
        q = (SHARE_MES_A_MES - share_antes) / (1 - share_antes)
        otros = out["Contract"] != "Month-to-month"
        pasan = otros & (rng.random(len(out)) < q)
        out.loc[pasan, "Contract"] = "Month-to-month"
    share_despues = float((out["Contract"] == "Month-to-month").mean())

    # TotalCharges se recalcula para que sea coherente con los cambios
    # (en el dataset original queda vacio cuando tenure es 0).
    out["TotalCharges"] = (out["tenure"] * out["MonthlyCharges"]).round(2)
    out.loc[out["tenure"] == 0, "TotalCharges"] = np.nan

    parametros = {
        "seed": seed,
        "factor_tenure": FACTOR_TENURE,
        "factor_cargos_mensuales": FACTOR_CARGOS,
        "objetivo_share_month_to_month": SHARE_MES_A_MES,
        "share_month_to_month_antes": round(share_antes, 4),
        "share_month_to_month_despues": round(share_despues, 4),
    }
    return out, parametros
