import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def aumento():
    return keras.Sequential([layers.RandomFlip('horizontal_and_vertical'),
                             layers.RandomRotation(0.1),
                             layers.RandomZoom(0.1)], name='aumento')


def cnn_base(tam=128, filtros=(32, 64, 128), dropout=0.3, usar_pool=True, usar_aug=True, n=4):
    inp = layers.Input((tam, tam, 3), name='entrada')
    x = layers.Rescaling(1 / 255., name='normalizar')(inp)
    if usar_aug:
        x = aumento()(x)
    for i, f in enumerate(filtros, 1):
        x = layers.Conv2D(f, 3, activation='relu', name=f'conv{i}')(x)
        if usar_pool:
            x = layers.MaxPooling2D(2, name=f'pool{i}')(x)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name='dropout')(x)
    out = layers.Dense(n, activation='softmax', name='salida')(x)
    return keras.Model(inp, out, name='cnn_base')


def transfer(tam=224, n=4, dropout=0.3, usar_aug=True):
    base = keras.applications.MobileNetV2(input_shape=(tam, tam, 3), include_top=False, weights='imagenet')
    base.trainable = False
    inp = layers.Input((tam, tam, 3), name='entrada')
    x = layers.Rescaling(1 / 127.5, offset=-1, name='normalizar')(inp)  # equivale a preprocess_input
    if usar_aug:
        x = aumento()(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dropout(dropout, name='dropout')(x)
    out = layers.Dense(n, activation='softmax', name='salida')(x)
    return keras.Model(inp, out, name='mobilenetv2_maiz'), base


def caracteristicas(X):
    """Características simples para el Pipeline de scikit-learn: histograma RGB + imagen 32x32."""
    out = []
    for im in X:
        h = np.concatenate([np.histogram(im[..., c], bins=16, range=(0, 256))[0] for c in range(3)]).astype('float32')
        h /= h.sum()
        peq = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype('float32').ravel() / 255
        out.append(np.concatenate([h, peq]))
    return np.array(out)
