"""API de clasificación de la calidad del grano de maíz (broken, discolored, pure, silkcut).

La inferencia se hace con TensorFlow Lite (modelos/modelo.tflite). El preprocesamiento es el
mismo del entrenamiento, la evaluación y la prueba de campo del notebook: se corrige la
orientación EXIF, se pasa a RGB y se redimensiona con tf.image.resize_with_pad (conserva la
proporción y rellena), igual que src/datos.py::redimensionar. La normalización va dentro del
modelo, así que la entrada son píxeles float32 en el rango 0-255.
"""
import io
import json
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

AQUI = Path(__file__).resolve().parent
MODELOS = Path(os.getenv('MODELOS_DIR', AQUI.parent / 'modelos'))
DB = Path(os.getenv('DB_PATH', AQUI / 'datos' / 'historial.db'))
MAX_BYTES = 10 * 1024 * 1024
MAX_LADO = 1600  # mismo tope de tamaño que la prueba de campo del notebook

CFG = json.loads((MODELOS / 'config.json').read_text(encoding='utf-8'))
CLASES, TAM = CFG['clases'], int(CFG['tam_imagen'])
UMBRAL = float(os.getenv('UMBRAL', CFG['umbral']))
ARCHIVO_MODELO = os.getenv('ARCHIVO_MODELO', CFG.get('archivo_modelo', 'modelo.tflite'))

INTERPRETE = tf.lite.Interpreter(model_path=str(MODELOS / ARCHIVO_MODELO))
INTERPRETE.allocate_tensors()
ENTRADA = INTERPRETE.get_input_details()[0]
SALIDA = INTERPRETE.get_output_details()[0]
if ENTRADA['dtype'] != np.float32 or tuple(ENTRADA['shape'][1:]) != (TAM, TAM, 3):
    raise RuntimeError(f"El modelo {ARCHIVO_MODELO} debe recibir float32 de forma (1, {TAM}, {TAM}, 3); "
                       f"recibe {ENTRADA['dtype'].__name__} {tuple(ENTRADA['shape'])}")
CERROJO = threading.Lock()  # tf.lite.Interpreter no es seguro entre hilos


def inferir(x: np.ndarray) -> np.ndarray:
    """x: float32 (1, TAM, TAM, 3) en rango 0-255. Devuelve las probabilidades por clase."""
    with CERROJO:
        INTERPRETE.set_tensor(ENTRADA['index'], x)
        INTERPRETE.invoke()
        return INTERPRETE.get_tensor(SALIDA['index'])[0].copy()


inferir(np.zeros((1, TAM, TAM, 3), 'float32'))  # calienta el intérprete

DB.parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(DB) as c:
    c.execute('''CREATE TABLE IF NOT EXISTS resultados(
                 id INTEGER PRIMARY KEY AUTOINCREMENT, fecha TEXT, dispositivo TEXT,
                 parcela TEXT, clase TEXT, confianza REAL, concluyente INTEGER)''')

app = FastAPI(title='Calidad del grano de maíz', version='1.1')
app.mount('/static', StaticFiles(directory=AQUI / 'static'), name='static')


class Resultado(BaseModel):
    dispositivo: str
    parcela: str
    clase: str
    confianza: float
    concluyente: bool = True
    fecha: Optional[str] = None


def preprocesar(datos: bytes) -> np.ndarray:
    """Bytes de una imagen -> float32 (1, TAM, TAM, 3) con el preprocesamiento del entrenamiento."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(datos))).convert('RGB')
        x = tf.convert_to_tensor(np.asarray(img), dtype=tf.uint8)
    except Exception:
        raise HTTPException(400, 'El archivo no es una imagen válida (JPG o PNG)')
    h, w = int(x.shape[0]), int(x.shape[1])
    if max(h, w) > MAX_LADO:  # reducción por área, equivalente a cv2.INTER_AREA del notebook
        s = MAX_LADO / max(h, w)
        x = tf.image.resize(x, (max(1, round(h * s)), max(1, round(w * s))), method='area')
        x = tf.cast(tf.round(x), tf.uint8)
    # Idéntico a src/datos.py::redimensionar
    x = tf.cast(tf.round(tf.image.resize_with_pad(x, TAM, TAM)), tf.uint8)
    return x.numpy().astype('float32')[None]


@app.get('/')
def inicio():
    return FileResponse(AQUI / 'static' / 'index.html')


@app.get('/salud')
def salud():
    return {'estado': 'ok', 'modelo': CFG.get('modelo'), 'motor': 'TensorFlow Lite',
            'archivo_modelo': ARCHIVO_MODELO, 'clases': CLASES,
            'umbral': UMBRAL, 'tam_imagen': TAM}


@app.post('/predecir')
def predecir(archivo: UploadFile = File(...)):
    t0 = time.perf_counter()
    datos = archivo.file.read(MAX_BYTES + 1)
    if not datos:
        raise HTTPException(400, 'Archivo vacío')
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, 'La imagen excede 10 MB')
    x = preprocesar(datos)
    t1 = time.perf_counter()
    p = inferir(x)
    t2 = time.perf_counter()
    i = int(p.argmax())
    conf = float(p[i])
    concl = conf >= UMBRAL
    return {'clase': CLASES[i] if concl else 'no concluyente',
            'clase_mas_probable': CLASES[i], 'probabilidad': round(conf, 4),
            'concluyente': concl, 'umbral': UMBRAL,
            'probabilidades': {c: round(float(v), 4) for c, v in zip(CLASES, p)},
            'tiempo_ms': round((t2 - t0) * 1e3, 1),      # lectura + preprocesamiento + inferencia
            'inferencia_ms': round((t2 - t1) * 1e3, 1)}  # solo el intérprete TFLite


@app.post('/resultados', status_code=201)
def guardar(r: Resultado):
    if r.clase not in CLASES + ['no concluyente']:
        raise HTTPException(422, f'Clase desconocida: {r.clase}')
    fecha = r.fecha or datetime.now().isoformat(timespec='seconds')
    with sqlite3.connect(DB) as c:
        c.execute('INSERT INTO resultados(fecha,dispositivo,parcela,clase,confianza,concluyente) '
                  'VALUES(?,?,?,?,?,?)',
                  (fecha, r.dispositivo, r.parcela, r.clase, r.confianza, int(r.concluyente)))
    return {'guardado': True}


@app.get('/resultados')
def listar(parcela: Optional[str] = None, limite: int = 200):
    q = 'SELECT fecha,dispositivo,parcela,clase,confianza,concluyente FROM resultados'
    args = []
    if parcela:
        q += ' WHERE parcela = ?'
        args.append(parcela)
    q += ' ORDER BY fecha DESC LIMIT ?'
    args.append(limite)
    with sqlite3.connect(DB) as c:
        filas = c.execute(q, args).fetchall()
    cols = ['fecha', 'dispositivo', 'parcela', 'clase', 'confianza', 'concluyente']
    return [dict(zip(cols, f)) for f in filas]
