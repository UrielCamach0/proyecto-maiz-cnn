import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

CLASES = ['broken', 'discolored', 'pure', 'silkcut']
SPLIT_DIR = '/content/maiz_split'
CSV = '/content/drive/MyDrive/proyecto_maiz/split_seed42.csv'
SEED = 42


def redimensionar(img, tam):
    """Misma función en entrenamiento, evaluación, campo y API: conserva proporción y rellena."""
    img = tf.image.resize_with_pad(img, tam, tam)
    return tf.cast(tf.round(img), tf.uint8)


def cargar_imagen(ruta, tam):
    img = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
    return redimensionar(img, tam)


def tabla():
    df = pd.read_csv(CSV)
    df['ruta'] = SPLIT_DIR + '/' + df.split + '/' + df.clase + '/' + df.filename
    df['y'] = df.clase.map({c: i for i, c in enumerate(CLASES)}).astype('int32')
    return df


def hacer_ds(df, split, tam, batch=64, entrenar=False):
    d = df[df.split == split]
    ds = tf.data.Dataset.from_tensor_slices((d.ruta.values, d.y.values))
    ds = ds.map(lambda r, y: (cargar_imagen(r, tam), y), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if entrenar:
        ds = ds.shuffle(2048, seed=SEED)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def pesos_clase(df):
    y = df[df.split == 'train'].y.values
    w = compute_class_weight('balanced', classes=np.arange(len(CLASES)), y=y)
    return {i: float(w[i]) for i in range(len(CLASES))}


def a_numpy(ds):
    X = np.concatenate([x.numpy() for x, _ in ds])
    y = np.concatenate([y.numpy() for _, y in ds])
    return X, y
