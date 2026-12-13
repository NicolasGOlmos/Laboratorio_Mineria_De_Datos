# Monitoreo de drift de datos (Evidently)

## Que se mide y por que

El modelo se entreno con una foto del pasado (el dataset historico). Si los
clientes que llegan a `/predict` empiezan a verse distintos, las predicciones
pueden perder calidad **sin que ningun error HTTP lo avise**: la API responde
200 y los logs estan limpios. Los dashboards de Prometheus/Grafana miran la
salud del SERVICIO; el drift mira la salud de los DATOS que entran al modelo.

Se compara una **referencia** (lo que el modelo vio) contra un **lote
actual** (lo que llega), variable por variable, con tests estadisticos de
Evidently (`DataDriftPreset`).

## Datos usados

Todo sale de `monitoring/drift/drift_report.py` (semilla fija 42). El dataset
historico se divide en partes **disjuntas**, para no comparar un dato contra si
mismo, y se suman dos lotes "actuales":

| Lote | Filas | Origen | Para que sirve |
|---|---|---|---|
| Referencia | 4225 | Historico (60 %) | Lo que "conoce" el modelo |
| Control | 1409 | Historico apartado, sin cambios | Debe NO dar drift: descarta falsas alarmas |
| **Produccion real** | 2500 | `data/production/customer_churn_current.csv` | **Analisis principal** |
| Simulado | 1409 | Historico apartado con cambios controlados | Debe dar drift en lo que se modifico: verifica el detector |

El lote de produccion no trae la columna `Churn` (en produccion la etiqueta
todavia no se conoce), asi que sirve para medir drift de entradas, no para
medir aciertos del modelo.

Reproducir (con el dataset historico bajado por DVC):

    pip install -r requirements-drift.txt
    python monitoring/drift/drift_report.py

Salida en `reports/drift/`: `drift_control.html`, `drift_produccion.html`,
`drift_simulado.html` (reportes interactivos), `resumen.json` y `resumen.md`.

## Resultados

| Lote | Columnas con drift | Drift del dataset |
|---|---|---|
| Control | 0 de 19 (0 %) | no |
| **Produccion real** | **10 de 19 (52.6 %)** | **si** (umbral 50 %) |
| Simulado | 4 de 19 (21.1 %) | no |

### Produccion real: variables con drift

| Variable | Test | Puntaje | Referencia -> produccion |
|---|---|---|---|
| `MonthlyCharges` | Wasserstein normalizada | 0.5012 | media 67.71 -> 80.30 |
| `tenure` | Wasserstein normalizada | 0.4859 | media 35.29 -> 26.16 meses |
| `TotalCharges` | Wasserstein normalizada | 0.1635 | media 2299.75 -> 2044.25 |
| `InternetService` | Jensen-Shannon | 0.1221 | Fiber optic 44.1 % -> 58.6 %; sin internet 22.6 % -> 11.4 % |
| `OnlineSecurity` | Jensen-Shannon | 0.1259 | sin internet 22.6 % -> 11.4 %; "No" 44.4 % -> 59.9 % |
| `StreamingTV` | Jensen-Shannon | 0.1261 | sin internet 22.6 % -> 11.4 %; "Yes" 37.8 % -> 52.6 % |
| `StreamingMovies` | Jensen-Shannon | 0.1228 | sin internet 22.6 % -> 11.4 %; "Yes" 37.4 % -> 51.4 % |
| `TechSupport` | Jensen-Shannon | 0.1165 | sin internet 22.6 % -> 11.4 %; "No" 46.7 % -> 59.9 % |
| `DeviceProtection` | Jensen-Shannon | 0.1093 | sin internet 22.6 % -> 11.4 %; "No" 41.3 % -> 50.9 % |
| `OnlineBackup` | Jensen-Shannon | 0.1061 | sin internet 22.6 % -> 11.4 %; "No" 43.4 % -> 50.2 % |

Sin drift (puntaje por debajo de 0.1): `Contract` (0.0975), `PaymentMethod`
(0.0757), `PaperlessBilling` (0.0593), `Dependents`, `Partner`, `MultipleLines`,
`PhoneService`, `SeniorCitizen` y `gender`.

## Interpretacion tecnica

**Los tests.** Para variables numericas se usa la distancia de Wasserstein
normalizada: cuanto hay que "mover" una distribucion para convertirla en la otra,
en unidades de la dispersion de la referencia. Para categoricas, la distancia de
Jensen-Shannon, que compara las proporciones de cada categoria. Evidently marca
drift cuando el puntaje supera 0.1. Los puntajes no se comparan entre tipos de
variable, solo contra el umbral propio.

**El control valida el detector.** En el lote sin cambios ninguna variable
supero el umbral y el puntaje mas alto fue 0.0456 (`MonthlyCharges`); las
categoricas no pasaron de 0.0271. Ese es el "ruido de muestreo": diferencias de
ese orden aparecen por azar. Los puntajes del lote real (0.10 a 0.50) estan por
encima.

**Diez columnas, pero tres causas.** El 52.6 % sobreestima la amplitud del
cambio. Siete de las diez columnas con drift cuentan la misma historia: la
proporcion de clientes **sin servicio de internet** se redujo a la mitad
(22.6 % -> 11.4 %), y esa categoria aparece a la vez en `InternetService` y en
los seis servicios adicionales (`OnlineSecurity`, `OnlineBackup`,
`DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`). Es un
unico fenomeno que se refleja en siete columnas. Las otras causas son
`MonthlyCharges` (mas alto) y `tenure` (mas bajo); `TotalCharges` es
consecuencia de ambas, porque es aproximadamente `tenure * MonthlyCharges`, y su
puntaje es menor (0.16) porque un cargo mas alto y una antiguedad menor se
compensan en parte en el producto.

**Perfil del lote nuevo.** Comparado con lo que vio el modelo, el lote actual
tiene mas clientes con fibra optica (44.1 % -> 58.6 %), cargos mensuales mas
altos (+18.6 % en promedio) y menos antiguedad (-9 meses en promedio). Mirando
solo a los clientes que si tienen internet (calculo propio a partir de la tabla
anterior), el uso de servicios cambia de forma distinta segun el tipo:
streaming sube (`StreamingTV` 48.8 % -> 59.4 %, `StreamingMovies` 48.3 % ->
58.0 %), mientras seguridad en linea y soporte tecnico bajan (`OnlineSecurity`
42.5 % -> 32.4 %, `TechSupport` 39.5 % -> 32.4 %). Es decir, hay mas clientes
nuevos, con fibra y mas consumo de streaming, y menos con servicios de
proteccion. **Hipotesis (no comprobada aca):** ese perfil podria tener otra
tasa de abandono que la historica; se verifica con la tasa de churn por
segmento del analisis exploratorio de la Entrega 1.

**Variables en observacion.** `Contract` quedo en 0.0975, apenas por debajo del
umbral de 0.1 (la proporcion de contratos mes a mes pasa de 55.2 % a cerca del
67 % en el lote actual), y `PaymentMethod` (0.0757) y `PaperlessBilling`
(0.0593) estan por encima del ruido del control aunque no cruzan el umbral. El
umbral es un corte duro: estas tres se tratan como "en observacion", no como
"sin cambios".

**El indicador global es fragil en las dos direcciones.** En el lote real marca
drift por apenas 2.6 puntos (10 de 19 columnas; con 9 daria 47.4 % y diria "no"),
inflado por las siete columnas que comparten una causa. En el lote simulado paso
lo contrario: cambios grandes en tres variables centrales (`tenure`,
`MonthlyCharges`, `Contract`) dejaron el indicador global en "no" (4 de 19,
21.1 %). Conclusion practica: el detalle por variable manda, y el indicador
global solo se usa como resumen.

**El lote simulado confirma que el detector funciona.** Marco las tres
variables que se alteraron (`tenure` 0.94, `MonthlyCharges` 0.73, `Contract`
0.15) mas `TotalCharges` (0.48), que se recalculo a partir de ellas, y ninguna de
las otras 15.

## Que NO dice este analisis

- **Drift no es degradacion.** Que las entradas cambien no prueba que el modelo
  acierte menos; solo avisa que opera fuera de lo que vio. Para saberlo hacen
  falta las etiquetas reales (quien se fue de verdad), que llegan con demora.
- **No se conoce la causa del cambio.** Los datos son coherentes entre si (una
  sola causa visible en siete columnas), lo que apunta mas a un cambio en la base
  de clientes que a un campo roto; pero eso lo tiene que confirmar quien provee
  los datos.
- **Un test por variable, sin correccion por comparaciones multiples:** con 19
  variables alguna podria cruzar el umbral por azar. El control (0 de 19)
  sugiere que el umbral es razonable para estos tamanos de muestra.

## Accion recomendada (decision humana, no automatica)

El drift **no dispara un reentrenamiento automatico**. Reentrenar sin revisar
puede empeorar las cosas: si el cambio viene de un error en la fuente, el modelo
nuevo aprenderia de datos defectuosos; y sin etiquetas no hay forma de comprobar
que el modelo nuevo sea mejor. La metrica prioritaria del proyecto es el
**recall de la clase Churn** (los falsos negativos son lo mas caro); es la que
hay que vigilar. Procedimiento:

1. **Mantener el modelo actual en produccion** (version fijada con
   `MODEL_VERSION`) y no tocar nada automaticamente.
2. **Confirmar con quien provee los datos** que el cambio es real (nuevo
   segmento de clientes, nueva campana, cambio de planes) y no un error de carga.
3. **Medir el efecto en las predicciones.** Mirar en Grafana el panel
   "Predicciones por nivel de riesgo": si el drift mueve la mezcla LOW/MEDIUM/HIGH,
   afecta las salidas. Se puede complementar puntuando el lote de produccion con
   el modelo registrado y comparando la proporcion de riesgo contra la del historico.
4. **Esperar o conseguir etiquetas** y evaluar el modelo actual sobre datos
   recientes con las mismas metricas de la Entrega 1, comparando el recall con el
   de entrenamiento.
5. **Decidir segun el resultado:**

| Situacion | Accion |
|---|---|
| El cambio es un error de datos | Corregir la fuente; no tocar el modelo |
| Drift real y las metricas se mantienen | Documentar y seguir monitoreando |
| Drift real y el recall de Churn cae de forma sostenida (caida a acordar con el negocio) | Reentrenar de forma controlada (abajo) |
| **Drift real y sin etiquetas para evaluar (el caso actual)** | Mantener el modelo, vigilar de cerca las variables en observacion, acordar con el negocio un plazo para obtener etiquetas y tener listo el reentrenamiento |

6. **Si se reentrena, mantener la trazabilidad del proyecto:** nueva version del
   dataset en DVC, nuevo run en MLflow, nueva version registrada en el Model
   Registry, comparacion contra la version actual y, recien entonces, despliegue
   por el pipeline de CI/CD fijando `MODEL_VERSION`. El rollback es volver a la
   version anterior en el `.env` y reiniciar el servicio.

## Limitaciones y trabajo futuro

- Hoy **no se guardan los datos de entrada de `/predict`** (a proposito: los
  logs no incluyen datos personales). Para medir drift real sobre trafico en
  vivo habria que guardar una muestra de forma controlada y anonimizada, con la
  autorizacion que corresponda; el script acepta cualquier CSV con las mismas
  columnas.
- El reporte se corre a mano. En produccion se programaria de forma periodica
  (por ejemplo semanal) y se exportaria un indicador a Prometheus para alertar.
- Umbral y tests son los que trae Evidently por defecto; se podrian calibrar
  con el comportamiento historico del negocio.
