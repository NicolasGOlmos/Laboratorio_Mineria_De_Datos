"""Tests de la preparacion y simulacion de drift (no requieren Evidently)."""

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import simulacion as sim


def _dataset(n: int = 1000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = {
        "customerID": [f"C{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice([0, 1], n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.integers(0, 73, n),
        "PhoneService": rng.choice(["Yes", "No"], n),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.25, 0.25]),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n),
        "MonthlyCharges": rng.uniform(20, 110, n).round(2),
        "Churn": rng.choice(["Yes", "No"], n),
    }
    df = pd.DataFrame(d)
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # como en el dataset real
    return df


def testeo_preparar_descarta_id_y_etiqueta_y_normaliza_tipos():
    out = sim.preparar(_dataset())

    assert "customerID" not in out.columns and "Churn" not in out.columns
    assert list(out.columns) == sim.COLUMNAS_FEATURES
    assert pd.api.types.is_float_dtype(out["TotalCharges"])
    assert out["TotalCharges"].isna().any()  # los " " pasan a NaN
    assert set(out["SeniorCitizen"].unique()) <= {"0", "1"}


def testeo_preparar_avisa_si_faltan_columnas():
    with pytest.raises(ValueError, match="faltan columnas"):
        sim.preparar(_dataset().drop(columns=["Contract"]))


def testeo_dividir_genera_partes_disjuntas_y_reproducibles():
    datos = sim.preparar(_dataset(1000))
    datos["id"] = range(len(datos))

    ref, control, prod = sim.dividir(datos, seed=7)
    ref2, _, _ = sim.dividir(datos, seed=7)

    assert len(ref) == 600 and len(control) == 200 and len(prod) == 200
    ids = [set(x["id"]) for x in (ref, control, prod)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert ref["id"].tolist() == ref2["id"].tolist()


def testeo_simular_drift_aplica_los_cambios_pedidos():
    base = sim.preparar(_dataset(2000))

    lote, params = sim.simular_drift(base, seed=3)

    assert lote["tenure"].mean() < base["tenure"].mean() * 0.6
    assert lote["MonthlyCharges"].mean() == pytest.approx(base["MonthlyCharges"].mean() * 1.25, rel=0.01)
    assert (lote["Contract"] == "Month-to-month").mean() == pytest.approx(0.75, abs=0.03)
    assert params["share_month_to_month_despues"] == pytest.approx(0.75, abs=0.03)
    esperado = (lote["tenure"] * lote["MonthlyCharges"]).round(2)
    con_total = lote["tenure"] > 0
    assert np.allclose(lote.loc[con_total, "TotalCharges"], esperado[con_total])
    assert lote.loc[~con_total, "TotalCharges"].isna().all()


def testeo_simular_drift_no_modifica_el_original_y_es_reproducible():
    base = sim.preparar(_dataset(500))
    copia = base.copy()

    a, _ = sim.simular_drift(base, seed=11)
    b, _ = sim.simular_drift(base, seed=11)

    pd.testing.assert_frame_equal(base, copia)
    pd.testing.assert_frame_equal(a, b)
