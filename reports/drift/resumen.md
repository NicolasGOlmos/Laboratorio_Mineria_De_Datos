# Resumen del reporte de drift

Referencia: 4225 filas. Lote de produccion simulado: 1409 filas.

## Cambios aplicados al lote simulado

- `tenure` multiplicado por 0.5.
- `MonthlyCharges` multiplicado por 1.25.
- Contratos `Month-to-month`: de 52% a 75%.
- `TotalCharges` recalculado como `tenure * MonthlyCharges`.

## Lote de control (sin cambios)

Columnas con drift: 0 de 19 (0.0 %). Drift del dataset: no.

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

## Lote simulado (con cambios)

Columnas con drift: 4 de 19 (21.1 %). Drift del dataset: no.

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

## Decision sugerida

El script solo informa: no reentrena ni reemplaza el modelo. Ver `docs/drift.md`.
