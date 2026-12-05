import time

import matplotlib.pyplot as plt
from tensorflow import keras


def compilar(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])


def entrenar(model, ds_tr, ds_va, pesos, epocas, lr, ruta=None, umbral=None, paciencia=6, verbose=2):
    compilar(model, lr)
    cbs = [keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
           keras.callbacks.EarlyStopping(monitor='val_loss', patience=paciencia, restore_best_weights=True)]
    if ruta:
        cbs.append(keras.callbacks.ModelCheckpoint(ruta, monitor='val_loss', save_best_only=True,
                                                   initial_value_threshold=umbral))
    t = time.time()
    h = model.fit(ds_tr, validation_data=ds_va, epochs=epocas, class_weight=pesos,
                  callbacks=cbs, verbose=verbose)
    return h.history, time.time() - t


def curvas(hist, titulo, ruta_png, corte=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k, nom in zip(ax, ['loss', 'accuracy'], ['Pérdida', 'Exactitud']):
        a.plot(hist[k], label='entrenamiento')
        a.plot(hist['val_' + k], label='validación')
        if corte:
            a.axvline(corte - 0.5, ls='--', c='gray', label='inicio ajuste fino')
        a.set_title(f'{titulo} · {nom}')
        a.set_xlabel('época')
        a.legend()
        a.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(ruta_png, dpi=150)
    plt.show()
