import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def predecir(model, ds):
    p = model.predict(ds, verbose=0)
    y = np.concatenate([y.numpy() for _, y in ds])
    return y, p


def metricas(y, p):
    yh = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yh, average='macro', zero_division=0)
    return dict(accuracy=float(accuracy_score(y, yh)), precision_macro=float(pr),
                recall_macro=float(rc), f1_macro=float(f1))


def reporte(y, p, nombre, clases, ruta_png):
    yh = p.argmax(1)
    print(f'\n===== {nombre} =====')
    print(classification_report(y, yh, target_names=clases, digits=4))
    cm = confusion_matrix(y, yh)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, M, tit, fmt in zip(ax, [cm, cmn], ['Conteos', 'Normalizada por fila'], ['d', '.2f']):
        a.imshow(M, cmap='Blues')
        a.set_title(f'{nombre} · {tit}')
        a.set_xticks(range(len(clases)))
        a.set_xticklabels(clases, rotation=30)
        a.set_yticks(range(len(clases)))
        a.set_yticklabels(clases)
        for i in range(len(clases)):
            for j in range(len(clases)):
                a.text(j, i, format(M[i, j], fmt), ha='center', va='center',
                       color='white' if M[i, j] > M.max() / 2 else 'black')
        a.set_xlabel('predicha')
        a.set_ylabel('real')
    plt.tight_layout()
    plt.savefig(ruta_png, dpi=150)
    plt.show()
    return cm
