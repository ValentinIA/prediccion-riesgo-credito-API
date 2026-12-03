---
title: API de riesgo de crédito
emoji: 💳
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
license: mit
short_description: Probabilidad de impago con seis modelos de ML (FastAPI)
---

# API de predicción de riesgo de crédito

API REST hecha con **FastAPI** que calcula la **probabilidad de impago** de una solicitud de préstamo con seis modelos de *machine learning*. Es el backend de la demo interactiva de mi [portfolio](https://valentin-portfolio.streamlit.app).

Los modelos se entrenan y evalúan en el repositorio del proyecto: [prediccion-riesgo-credito](https://github.com/ValentinIA/prediccion-riesgo-credito). Ahí están el análisis de datos, la preselección de variables y la comparación de algoritmos.

## Modelos

Cada modelo es un `Pipeline` de scikit-learn que incluye el preprocesado (*one-hot*, `log1p`, escalado MinMax), así que la API recibe los datos en crudo. Métricas sobre el conjunto de test (5.699 solicitudes, umbral 0,5):

| Modelo | Clave | AUC test | Precisión | Recall |
|---|---|---|---|---|
| **XGBoost** (por defecto) | `xgboost` | **0,946** | 0,94 | 0,73 |
| Gradient boosting por histogramas | `hist_gradient_boosting` | 0,943 | 0,94 | 0,71 |
| Random Forest | `random_forest` | 0,933 | 0,94 | 0,71 |
| Árbol de decisión | `arbol_decision` | 0,873 | 0,90 | 0,68 |
| KNN (k=5) | `knn` | 0,869 | 0,84 | 0,63 |
| Regresión logística | `regresion_logistica` | 0,863 | 0,74 | 0,49 |

Precisión y recall se refieren a la clase impago.

## Rutas

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/salud` | Estado y número de modelos cargados |
| `GET` | `/modelos` | Modelos disponibles con sus métricas |
| `POST` | `/predecir` | Predicción con un modelo (`?modelo=clave`, XGBoost por defecto) |
| `POST` | `/predecir/todos` | Predicción de los seis modelos para compararlos |

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{"ingreso": 45000, "propiedad_vivienda": "RENT", "duracion_empleo": 3,
       "intencion_prestamo": "EDUCATION", "tasa_interes": 12.5, "monto_prestamo": 10000}'
```

```json
{"modelo": "xgboost", "nombre": "XGBoost", "probabilidad_impago": 0.0568, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5}
```

**Documentación completa**, con todos los campos, errores y ejemplos en Python: [`docs/API.md`](docs/API.md). Con la API en marcha, la documentación interactiva está en `/docs`.

## Ejecutar en local

Requiere Python 3.10. Las versiones de `api/requirements.txt` están fijadas a las usadas en el entrenamiento: un `.joblib` puede fallar si se carga con otra versión de scikit-learn o xgboost.

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload
```

Tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

## Despliegue con Docker

```bash
docker build -t riesgo-credito-api .
docker run -p 8000:8000 -e CORS_ORIGINS=https://valentin-portfolio.streamlit.app riesgo-credito-api
```

El contenedor escucha en el puerto de la variable `PORT`, que inyectan plataformas como Render, Railway o Hugging Face Spaces.

| Variable | Por defecto | Descripción |
|---|---|---|
| `CORS_ORIGINS` | `*` | Orígenes permitidos, separados por comas |
| `MODELO_POR_DEFECTO` | `xgboost` | Modelo de `/predecir` si no se indica otro |
| `UMBRAL` | `0.5` | Probabilidad a partir de la cual se predice impago |

## Estructura

```
.
├── api/
│   ├── main.py            # Aplicación FastAPI y rutas
│   ├── esquemas.py        # Validación de entrada y salida (Pydantic)
│   └── requirements.txt   # Dependencias fijadas
├── modelos/               # Seis pipelines .joblib + metricas.json
├── tests/test_api.py
├── docs/API.md
└── Dockerfile
```

## Limitaciones

El dataset ([Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset), Kaggle) es simulado. Esta API es una demostración técnica: no debe usarse para decidir préstamos reales.

## Licencia

MIT
