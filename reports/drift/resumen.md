# Resumen del reporte de drift

Referencia: 4225 filas del dataset historico (semilla 42).

## Lote de control (sin cambios)

Filas del historico apartadas, sin modificar. No deberia haber drift.

Filas del lote: 1409. Columnas con drift: 0 de 19 (0.0 %). Drift del dataset: no.

| Variable | Tipo | Test | Puntaje | Umbral | Drift |
|---|---|---|---|---|---|
| Contract | cat | Jensen-Shannon distance | 0.018 | 0.1 | no |
| Dependents | cat | Jensen-Shannon distance | 0.013 | 0.1 | no |
| DeviceProtection | cat | Jensen-Shannon distance | 0.0271 | 0.1 | no |
| InternetService | cat | Jensen-Shannon distance | 0.0167 | 0.1 | no |
| MonthlyCharges | num | Wasserstein distance (normed) | 0.0456 | 0.1 | no |
| MultipleLines | cat | Jensen-Shannon distance | 0.0069 | 0.1 | no |
| OnlineBackup | cat | Jensen-Shannon distance | 0.0193 | 0.1 | no |
| OnlineSecurity | cat | Jensen-Shannon distance | 0.0198 | 0.1 | no |
| PaperlessBilling | cat | Jensen-Shannon distance | 0.0211 | 0.1 | no |
| Partner | cat | Jensen-Shannon distance | 0.0111 | 0.1 | no |
| PaymentMethod | cat | Jensen-Shannon distance | 0.0097 | 0.1 | no |
| PhoneService | cat | Jensen-Shannon distance | 0.0005 | 0.1 | no |
| SeniorCitizen | cat | Jensen-Shannon distance | 0.0019 | 0.1 | no |
| StreamingMovies | cat | Jensen-Shannon distance | 0.0178 | 0.1 | no |
| StreamingTV | cat | Jensen-Shannon distance | 0.0165 | 0.1 | no |
| TechSupport | cat | Jensen-Shannon distance | 0.0169 | 0.1 | no |
| TotalCharges | num | Wasserstein distance (normed) | 0.0234 | 0.1 | no |
| gender | cat | Jensen-Shannon distance | 0.0087 | 0.1 | no |
| tenure | num | Wasserstein distance (normed) | 0.0338 | 0.1 | no |

## Lote de produccion real

Archivo `data\production\customer_churn_current.csv`. Es el analisis principal.

Filas del lote: 2500. Columnas con drift: 10 de 19 (52.6 %). Drift del dataset: SI.

| Variable | Tipo | Test | Puntaje | Umbral | Drift |
|---|---|---|---|---|---|
| DeviceProtection | cat | Jensen-Shannon distance | 0.1093 | 0.1 | **SI** |
| InternetService | cat | Jensen-Shannon distance | 0.1221 | 0.1 | **SI** |
| MonthlyCharges | num | Wasserstein distance (normed) | 0.5012 | 0.1 | **SI** |
| OnlineBackup | cat | Jensen-Shannon distance | 0.1061 | 0.1 | **SI** |
| OnlineSecurity | cat | Jensen-Shannon distance | 0.1259 | 0.1 | **SI** |
| StreamingMovies | cat | Jensen-Shannon distance | 0.1228 | 0.1 | **SI** |
| StreamingTV | cat | Jensen-Shannon distance | 0.1261 | 0.1 | **SI** |
| TechSupport | cat | Jensen-Shannon distance | 0.1165 | 0.1 | **SI** |
| TotalCharges | num | Wasserstein distance (normed) | 0.1635 | 0.1 | **SI** |
| tenure | num | Wasserstein distance (normed) | 0.4859 | 0.1 | **SI** |
| Contract | cat | Jensen-Shannon distance | 0.0975 | 0.1 | no |
| Dependents | cat | Jensen-Shannon distance | 0.0436 | 0.1 | no |
| MultipleLines | cat | Jensen-Shannon distance | 0.0223 | 0.1 | no |
| PaperlessBilling | cat | Jensen-Shannon distance | 0.0593 | 0.1 | no |
| Partner | cat | Jensen-Shannon distance | 0.0358 | 0.1 | no |
| PaymentMethod | cat | Jensen-Shannon distance | 0.0757 | 0.1 | no |
| PhoneService | cat | Jensen-Shannon distance | 0.0078 | 0.1 | no |
| SeniorCitizen | cat | Jensen-Shannon distance | 0.0084 | 0.1 | no |
| gender | cat | Jensen-Shannon distance | 0.0034 | 0.1 | no |

Valores concretos de las variables con drift (referencia vs actual):

- `MonthlyCharges`: media 67.71 -> 80.3
- `TotalCharges`: media 2299.75 -> 2044.25
- `tenure`: media 35.29 -> 26.16
- `InternetService`: DSL 33.3% -> 30.0%, Fiber optic 44.1% -> 58.6%, No 22.6% -> 11.4%
- `OnlineSecurity`: No 44.4% -> 59.9%, No internet service 22.6% -> 11.4%, Yes 32.9% -> 28.7%
- `OnlineBackup`: No 43.4% -> 50.2%, No internet service 22.6% -> 11.4%, Yes 34.0% -> 38.4%
- `DeviceProtection`: No 41.3% -> 50.9%, No internet service 22.6% -> 11.4%, Yes 36.0% -> 37.6%
- `TechSupport`: No 46.7% -> 59.9%, No internet service 22.6% -> 11.4%, Yes 30.6% -> 28.7%
- `StreamingTV`: No 39.6% -> 35.9%, No internet service 22.6% -> 11.4%, Yes 37.8% -> 52.6%
- `StreamingMovies`: No 39.9% -> 37.2%, No internet service 22.6% -> 11.4%, Yes 37.4% -> 51.4%

## Lote simulado (cambios controlados)

`tenure` x0.5, `MonthlyCharges` x1.25, contratos `Month-to-month` de 52% a 75%, `TotalCharges` recalculado. Se sabe de antemano que hay drift: verifica que el detector funciona.

Filas del lote: 1409. Columnas con drift: 4 de 19 (21.1 %). Drift del dataset: no.

| Variable | Tipo | Test | Puntaje | Umbral | Drift |
|---|---|---|---|---|---|
| Contract | cat | Jensen-Shannon distance | 0.1482 | 0.1 | **SI** |
| MonthlyCharges | num | Wasserstein distance (normed) | 0.7342 | 0.1 | **SI** |
| TotalCharges | num | Wasserstein distance (normed) | 0.4798 | 0.1 | **SI** |
| tenure | num | Wasserstein distance (normed) | 0.9405 | 0.1 | **SI** |
| Dependents | cat | Jensen-Shannon distance | 0.003 | 0.1 | no |
| DeviceProtection | cat | Jensen-Shannon distance | 0.0283 | 0.1 | no |
| InternetService | cat | Jensen-Shannon distance | 0.0202 | 0.1 | no |
| MultipleLines | cat | Jensen-Shannon distance | 0.0189 | 0.1 | no |
| OnlineBackup | cat | Jensen-Shannon distance | 0.0108 | 0.1 | no |
| OnlineSecurity | cat | Jensen-Shannon distance | 0.0197 | 0.1 | no |
| PaperlessBilling | cat | Jensen-Shannon distance | 0.0007 | 0.1 | no |
| Partner | cat | Jensen-Shannon distance | 0.007 | 0.1 | no |
| PaymentMethod | cat | Jensen-Shannon distance | 0.0037 | 0.1 | no |
| PhoneService | cat | Jensen-Shannon distance | 0.0064 | 0.1 | no |
| SeniorCitizen | cat | Jensen-Shannon distance | 0.0212 | 0.1 | no |
| StreamingMovies | cat | Jensen-Shannon distance | 0.0229 | 0.1 | no |
| StreamingTV | cat | Jensen-Shannon distance | 0.0222 | 0.1 | no |
| TechSupport | cat | Jensen-Shannon distance | 0.0109 | 0.1 | no |
| gender | cat | Jensen-Shannon distance | 0.0084 | 0.1 | no |

Valores concretos de las variables con drift (referencia vs actual):

- `MonthlyCharges`: media 67.71 -> 86.16
- `TotalCharges`: media 2299.75 -> 1550.4
- `tenure`: media 35.29 -> 17.61
- `Contract`: Month-to-month 55.2% -> 75.0%, One year 21.4% -> 11.4%, Two year 23.4% -> 13.6%

## Decision sugerida

El script solo informa: no reentrena ni reemplaza el modelo. Ver `docs/drift.md`.
