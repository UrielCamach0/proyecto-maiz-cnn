[README.md](https://github.com/user-attachments/files/35902499/README.md)
# Clasificación de la calidad del grano de maíz (Tema 3)

Proyecto integrador, agosto–diciembre 2026. Cómputo Suave y Programación para Inteligencia Artificial, Ingeniería en Inteligencia Artificial.
Autores: Kevin Uriel Camacho Juárez y Dulce María Ponce Ibarra.

Una red neuronal convolucional clasifica fotografías de granos de maíz en cuatro clases: `broken` (quebrado), `discolored` (decolorado), `pure` (sano) y `silkcut` (daño en la punta). El mejor modelo (MobileNetV2 por transferencia de aprendizaje, 224×224) se exporta a TensorFlow Lite y se sirve con una API FastAPI (inferencia con `tf.lite.Interpreter`) y una app web empaquetadas en Docker.

## Resultados principales (conjunto de prueba, 2,670 imágenes)

| Modelo | Exactitud | F1 macro |
|---|---|---|
| CNN base 128×128 (Keras) | 30.6 % | 0.1173 |
| MobileNetV2 224×224 (transferencia) | 65.2 % | 0.6188 |
| scikit-learn (Random Forest) | 62.8 % | 0.5382 |

- La CNN base no convergió en Keras; la misma arquitectura en PyTorch alcanzó 45.4 % de exactitud.
- TensorFlow Lite sin cuantizar: 8.91 MB, 100 % de concordancia con el modelo original y 8.51 ms por imagen en la CPU de Colab (criterio de latencia: ≤ 200 ms; Keras en CPU tardó 270 ms). La API usa esta versión. Cuantizado: 2.53 MB, con 89.7 % de concordancia.
- Umbral de confianza elegido en validación: 0.97 (se responde "no concluyente" por debajo).
- Detalles, tablas y análisis en el informe técnico.

## Estructura del repositorio

```
.
├── notebook/     Notebook de Colab ejecutado (.ipynb)
├── tutoriales/   Tutoriales oficiales de TensorFlow y PyTorch ejecutados
├── src/          datos.py, modelo.py, entrenar.py, evaluar.py
├── modelos/      modelo.tflite, config.json y modelos originales
├── api/          main.py, static/index.html, Dockerfile, requirements.txt
├── campo/        fotografías de campo
├── mediciones/   CSV de resultados y gráficas (.png)
└── README.md
```

## Modelos incluidos

| Archivo en `modelos/` | Uso |
|---|---|
| `modelo.tflite` | Modelo que ejecuta la API (MobileNetV2 exportado a TensorFlow Lite, sin cuantizar) |
| `config.json` | Clases, tamaño de imagen, normalización y umbral de confianza |
| `modelo_q.tflite` | Versión cuantizada (2.53 MB), solo para comparación y pruebas en el teléfono |
| `modelo_inferencia.keras`, `modelo_transfer.keras`, `modelo_cnn_base.keras`, `modelo_cnn_base.pt` | Modelos originales de Keras y PyTorch |

`modelo_sklearn.joblib` pesa 164 MB y supera el límite de 100 MB por archivo de GitHub, por lo que no se sube; se regenera con la sección de scikit-learn del notebook.

## Construir y ejecutar con Docker

Desde la raíz del repositorio (necesitas Docker instalado):

```bash
docker build -f api/Dockerfile -t maiz-api .
docker run --rm -p 8000:8000 -v maiz_datos:/app/api/datos maiz-api
```

- App web: http://localhost:8000 (vistas Diagnóstico e Historial).
- Documentación interactiva de la API: http://localhost:8000/docs
- Para usar el servicio desde un teléfono en la misma red Wi-Fi, abre `http://IP_DE_LA_COMPUTADORA:8000`.
- El volumen `maiz_datos` conserva el historial entre ejecuciones.

Las versiones de las dependencias están fijadas en `api/requirements.txt`: TensorFlow y Keras coinciden con las del entorno de entrenamiento y se añade Pillow para leer la orientación EXIF de las fotos. La imagen solo incluye `modelo.tflite` y `config.json` (el resto de `modelos/` se excluye con `.dockerignore`).

### Preprocesamiento

La API aplica el mismo preprocesamiento que el entrenamiento, la evaluación y la prueba de campo: corrige la orientación EXIF, convierte a RGB, redimensiona con `tf.image.resize_with_pad` a 224×224 conservando la proporción (igual que `redimensionar` en `src/datos.py`) y entrega píxeles `float32` en 0–255; la normalización está dentro del modelo. Las imágenes de más de 1600 px por lado se reducen antes, como en la prueba de campo.

### Umbral de confianza

El umbral viene de `modelos/config.json` (0.97). Con ese valor casi todas las fotos de campo devuelven "no concluyente", porque su confianza máxima fue 0.754. Para una demostración puedes bajarlo sin reentrenar:

```bash
docker run --rm -p 8000:8000 -e UMBRAL=0.5 -v maiz_datos:/app/api/datos maiz-api
```

## Endpoints

| Método y ruta | Descripción |
|---|---|
| `POST /predecir` | Recibe una imagen (campo `archivo`) y devuelve clase, probabilidad, probabilidades por clase, si es concluyente y los tiempos (`tiempo_ms` total, `inferencia_ms` solo del modelo) |
| `POST /resultados` | Guarda un diagnóstico enviado por la app móvil |
| `GET /resultados` | Lista diagnósticos; filtro opcional `?parcela=NOMBRE` |
| `GET /salud` | Estado del servicio, modelo cargado, clases y umbral |

Ejemplos:

```bash
curl http://localhost:8000/salud
curl -F "archivo=@campo/MAIZ1.jpg" http://localhost:8000/predecir
curl -X POST http://localhost:8000/resultados -H "Content-Type: application/json" \
     -d '{"dispositivo":"telefono1","parcela":"P1","clase":"pure","confianza":0.65}'
curl "http://localhost:8000/resultados?parcela=P1"
```

Errores: 400 si el archivo está vacío o no es una imagen, 413 si pesa más de 10 MB y 422 si la clase enviada a `/resultados` no existe.

## Reproducir el entrenamiento

1. Abrir el notebook de `notebook/` en Google Colab con GPU (T4) y ejecutar todas las celdas en orden.
2. Descargar el conjunto de datos desde la fuente indicada en *Datos y licencia*; la primera celda del notebook define las rutas de entrada y salida. El reparto 70/15/15 agrupado por `seed_id` (semilla 42) queda en `mediciones/split_seed42.csv`.
3. El código reutilizable está en `src/`: `datos.py` (carga, preprocesamiento y pesos de clase), `modelo.py` (CNN base, MobileNetV2 y características de scikit-learn), `entrenar.py` y `evaluar.py`.

## Datos y licencia

Nagar, S. (2024, 21 de diciembre). *Corn Seeds Dataset (CS_V1IMAGES)*. IHub-Data, IIIT Hyderabad; etiquetado por expertos de AdTech Corp. https://india-data.org/dataset-details/53a0923f-02f2-4fa5-a933-de04907e0ed6
Repositorio asociado: https://github.com/Naagar/Seeds_Classification
Licencia: acceso público bajo el *Data User Agreement (DUA) for Datasets Hosted on India Data For Agriculture Domain*. Las imágenes del conjunto no se incluyen en este repositorio.

## Uso responsable

El modelo apoya, no sustituye, el diagnóstico de un agrónomo. Su exactitud actual (65 %) no cumple el criterio de aceptación de 90 %, y la sensibilidad al ruido y a la iluminación se documenta en el informe. Las fotografías se procesan en la computadora local y no se envían a la nube.

## Declaración de uso de IA

Uso de IA total aproximado: 20%
Se utilizó el asistente Claude (Anthropic) como apoyo en errores del entrenamiento del código base del cuaderno de Colab debido a desconexion e importaciones, colaboracion con el Dockerfile. Gemini (Neon) analisis de errores en consola de powershell y en el borrador del informe técnico.  Los autores son la parte creativa del codigo, adicionalidad en entrenamiento, ejecutaron el código, obtuvieron los resultados, los revisaron y son responsables del contenido entregado.
