import os
import glob
import statistics
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, accuracy_score,
                              precision_score, recall_score, f1_score,
                              roc_curve, auc)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, AveragePooling2D, Flatten,
                                      Dense, Dropout, BatchNormalization,
                                      Activation, Input)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, Callback
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
warnings.filterwarnings("ignore", category=FutureWarning, module="tensorflow")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="tensorflow")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="tensorflow")


class AvaliacaoTesteCallback(Callback):
    def __init__(self, X_test, y_test_cat):
        super().__init__()
        self.X_test = X_test
        self.y_test_cat = y_test_cat
        self.test_loss = []
        self.test_accuracy = []

    def on_epoch_end(self, epoch, logs=None):
        loss, acc = self.model.evaluate(self.X_test, self.y_test_cat, verbose=0)
        self.test_loss.append(loss)
        self.test_accuracy.append(acc)


N_EXECUCOES = 5      

IMG_SIZE = 32
CHANNELS = 1
BATCH_SIZE = 32
EPOCHS = 60
AUGMENTATION_FACTOR = 5
INPUT_DIR = "input"
CASAL_DIRNAME = "casal"
VIOLENCIA_DIRNAME = "violencia"
OUTPUT_DIR = "resultados_multiplas_execucoes"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CASAL_DIR = os.path.join(INPUT_DIR, CASAL_DIRNAME)
VIOLENCIA_DIR = os.path.join(INPUT_DIR, VIOLENCIA_DIRNAME)



def carregar_imagens_da_pasta(pasta, label):
    extensoes = ("*.jpg", "*.jpeg", "*.png")
    caminhos = []
    for ext in extensoes:
        caminhos.extend(glob.glob(os.path.join(pasta, ext)))
        caminhos.extend(glob.glob(os.path.join(pasta, ext.upper())))

    X, y = [], []
    for caminho in caminhos:
        img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        # Filtro Gaussiano de suavização -- reduz ruído antes do resize
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=0)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        X.append(img)
        y.append(label)
    return X, y


def carregar_dataset():
    X_casal, y_casal = carregar_imagens_da_pasta(CASAL_DIR, label=0)
    X_viol, y_viol = carregar_imagens_da_pasta(VIOLENCIA_DIR, label=1)
    X = np.array(X_casal + X_viol, dtype="float32") / 255.0
    y = np.array(y_casal + y_viol, dtype="int32")
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, CHANNELS)
    return X, y


print("[ETAPA] Carregando dataset (uma única vez)...")
X, y = carregar_dataset()
print(f"[INFO] Dataset total: {X.shape[0]} imagens "
      f"(casal={np.sum(y==0)}, violencia={np.sum(y==1)})")


def multiplicar_dataset(X, y, datagen, fator, seed):
    if fator < 1:
        raise ValueError("AUGMENTATION_FACTOR precisa ser >= 1")
    blocos_X = [X.copy()]
    blocos_y = [y.copy()]
    for i in range(fator - 1):
        X_aug_bloco = np.empty_like(X)
        gerador = datagen.flow(X, y, batch_size=len(X), shuffle=False, seed=seed + i + 1)
        X_batch_aug, _ = next(gerador)
        X_aug_bloco[:] = X_batch_aug
        blocos_X.append(X_aug_bloco)
        blocos_y.append(y.copy())
    X_final = np.concatenate(blocos_X, axis=0)
    y_final = np.concatenate(blocos_y, axis=0)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(X_final))
    return X_final[indices], y_final[indices]


def construir_lenet(input_shape=(IMG_SIZE, IMG_SIZE, CHANNELS), num_classes=2):
    modelo = Sequential(name="LeNet5_Deteccao_Violencia")
    modelo.add(Input(shape=input_shape))
    modelo.add(Conv2D(6, kernel_size=(5, 5), strides=1, padding="same"))
    modelo.add(BatchNormalization())
    modelo.add(Activation("tanh"))
    modelo.add(AveragePooling2D(pool_size=(2, 2), strides=2))

    modelo.add(Conv2D(16, kernel_size=(5, 5), strides=1, padding="valid"))
    modelo.add(BatchNormalization())
    modelo.add(Activation("tanh"))
    modelo.add(AveragePooling2D(pool_size=(2, 2), strides=2))

    modelo.add(Flatten())
    modelo.add(Dense(120))
    modelo.add(BatchNormalization())
    modelo.add(Activation("tanh"))
    modelo.add(Dropout(0.3))

    modelo.add(Dense(84))
    modelo.add(BatchNormalization())
    modelo.add(Activation("tanh"))
    modelo.add(Dropout(0.3))

    modelo.add(Dense(num_classes, activation="softmax"))
    return modelo


resultados = []
historicos = []          # guarda o history de cada execução (accuracy/loss por época)
curvas_roc = []           # guarda (fpr, tpr, auc) de cada execução
matrizes_confusao = []    # guarda a matriz de confusão normalizada de cada execução

for execucao in range(1, N_EXECUCOES + 1):
    print(f"\n{'='*70}")
    print(f"[EXECUÇÃO {execucao}/{N_EXECUCOES}]")
    print(f"{'='*70}")

    # Divisão treino/val/teste (varia a cada execução, sem seed fixa)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp
    )

    # Augmentation
    seed_execucao = np.random.randint(0, 1_000_000)
    datagen_treino = ImageDataGenerator(
        rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
        zoom_range=0.1, shear_range=10, horizontal_flip=True,
        brightness_range=[0.8, 1.2], fill_mode="nearest"
    )
    datagen_treino.fit(X_train)
    X_train_aug, y_train_aug = multiplicar_dataset(
        X_train, y_train, datagen_treino, fator=AUGMENTATION_FACTOR, seed=seed_execucao
    )

    y_train_cat = to_categorical(y_train_aug, num_classes=2)
    y_val_cat = to_categorical(y_val, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)

    # Modelo 
    tf.keras.backend.clear_session()
    modelo = construir_lenet()
    modelo.compile(optimizer=Adam(learning_rate=1e-3),
                    loss="categorical_crossentropy", metrics=["accuracy"])

    callback_teste = AvaliacaoTesteCallback(X_test, y_test_cat)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callback_teste,
    ]

    historico = modelo.fit(
        X_train_aug, y_train_cat,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS,
        callbacks=callbacks,
        shuffle=True,
        verbose=0   
    )

    historico.history["test_loss"] = callback_teste.test_loss
    historico.history["test_accuracy"] = callback_teste.test_accuracy

    # Avaliação no teste 
    test_loss, test_acc_keras = modelo.evaluate(X_test, y_test_cat, verbose=0)
    y_pred_probs = modelo.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = y_test

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs[:, 1])
    roc_auc = auc(fpr, tpr)

    print(f"[RESULTADO] Acurácia={acc:.4f}  Precisão={prec:.4f}  "
          f"Recall={rec:.4f}  F1={f1:.4f}  AUC={roc_auc:.4f}  Loss={test_loss:.4f}")

    # Guarda dados extras para os gráficos agregados
    historicos.append(historico.history)
    curvas_roc.append((fpr, tpr, roc_auc))
    matrizes_confusao.append(confusion_matrix(y_true, y_pred, normalize="true"))

    resultados.append({
        "execucao": execucao,
        "loss": test_loss,
        "acuracia": acc,
        "precisao": prec,
        "recall": rec,
        "f1": f1,
        "auc": roc_auc,
    })

# Salvando resultados em CSV
df = pd.DataFrame(resultados)
df.to_csv(os.path.join(OUTPUT_DIR, "resultados_todas_execucoes.csv"), index=False)

metricas = ["loss", "acuracia", "precisao", "recall", "f1", "auc"]

resumo = {
    "métrica": metricas,
    "mediana": [statistics.median(df[m]) for m in metricas],
    "média": [df[m].mean() for m in metricas],
    "desvio_padrão": [df[m].std() for m in metricas],
    "mínimo": [df[m].min() for m in metricas],
    "máximo": [df[m].max() for m in metricas],
}
df_resumo = pd.DataFrame(resumo)

print(f"\n{'='*70}")
print(f"RESUMO DE {N_EXECUCOES} EXECUÇÕES (conjunto de TESTE)")
print(f"{'='*70}")
print(df_resumo.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

df_resumo.to_csv(os.path.join(OUTPUT_DIR, "resumo_estatistico.csv"), index=False)

with open(os.path.join(OUTPUT_DIR, "resumo_estatistico.txt"), "w", encoding="utf-8") as f:
    f.write(f"RESUMO DE {N_EXECUCOES} EXECUÇÕES (conjunto de TESTE)\n\n")
    f.write(df_resumo.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    f.write("\n\n--- Todas as execuções individuais ---\n")
    f.write(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print(f"\n[INFO] Resultados salvos em '{OUTPUT_DIR}/'")



# Gráficos agregados (accuracy/loss) de todas as execuções
def _preencher_ate_tamanho_maximo(lista_valores, tamanho_max):

    faltando = tamanho_max - len(lista_valores)
    if faltando > 0:
        lista_valores = lista_valores + [lista_valores[-1]] * faltando
    return lista_valores


def plotar_curvas_agregadas(historicos, chave_treino, chave_val, chave_teste,
                             titulo, ylabel, nome_arquivo, estatistica="mediana"):
    if estatistica == "mediana":
        func_agregacao = np.median
        rotulo = "mediana"
    elif estatistica == "media":
        func_agregacao = np.mean
        rotulo = "média"
    else:
        raise ValueError("estatistica precisa ser 'mediana' ou 'media'")

    tamanho_max = max(len(h[chave_treino]) for h in historicos)
    epocas = np.arange(1, tamanho_max + 1)

    matriz_treino = np.array([
        _preencher_ate_tamanho_maximo(h[chave_treino], tamanho_max) for h in historicos
    ])
    matriz_val = np.array([
        _preencher_ate_tamanho_maximo(h[chave_val], tamanho_max) for h in historicos
    ])
    matriz_teste = np.array([
        _preencher_ate_tamanho_maximo(h[chave_teste], tamanho_max) for h in historicos
    ])

    agregado_treino = func_agregacao(matriz_treino, axis=0)
    agregado_val = func_agregacao(matriz_val, axis=0)
    agregado_teste = func_agregacao(matriz_teste, axis=0)


    plt.figure(figsize=(9, 6))

    # Curvas individuais (finas e semi-transparentes) de cada execução
    for i in range(len(historicos)):
        plt.plot(epocas, matriz_treino[i], color="steelblue", alpha=0.15, linewidth=1)
        plt.plot(epocas, matriz_val[i], color="darkorange", alpha=0.15, linewidth=1)
        plt.plot(epocas, matriz_teste[i], color="seagreen", alpha=0.15, linewidth=1)

    # Agregado (linhas grossas, em destaque)
    plt.plot(epocas, agregado_treino, color="steelblue", linewidth=2.5,
              label=f"Treino ({rotulo})")
    plt.plot(epocas, agregado_val, color="darkorange", linewidth=2.5,
              label=f"Validação ({rotulo})")
    plt.plot(epocas, agregado_teste, color="seagreen", linewidth=2.5,
              label=f"Teste ({rotulo})")

    plt.title(f"{titulo} ({len(historicos)} execuções)")
    plt.xlabel("Épocas")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, nome_arquivo), dpi=150)
    plt.close()



plotar_curvas_agregadas(historicos, "accuracy", "val_accuracy", "test_accuracy",
                         "Acurácia da performance mediana", "Acurácia",
                         "grafico_accuracy_multiplas_execucoes.png", estatistica="mediana")
plotar_curvas_agregadas(historicos, "accuracy", "val_accuracy", "test_accuracy",
                         "Acurácia da performance média", "Acurácia",
                         "grafico_accuracy_multiplas_execucoes_media.png", estatistica="media")
plotar_curvas_agregadas(historicos, "loss", "val_loss", "test_loss",
                         "Perda da performance mediana", "Perda",
                         "grafico_loss_multiplas_execucoes.png", estatistica="mediana")
plotar_curvas_agregadas(historicos, "loss", "val_loss", "test_loss",
                         "Perda da performance média", "Perda",
                         "grafico_loss_multiplas_execucoes_media.png", estatistica="media")
print(f"[INFO] Gráficos de accuracy/loss (mediana e média) salvos em '{OUTPUT_DIR}/'")


# Gráfico da curva ROC agregada (mediana e média das N execuções)
fpr_grid = np.linspace(0, 1, 100)
tprs_interpolados = []

for fpr_i, tpr_i, auc_i in curvas_roc:
    tpr_interp = np.interp(fpr_grid, fpr_i, tpr_i)
    tpr_interp[0] = 0.0
    tprs_interpolados.append(tpr_interp)


def plotar_roc_agregada(nome_arquivo, estatistica="mediana"):
    if estatistica == "mediana":
        func_agregacao = np.median
        rotulo = "mediana"
    elif estatistica == "media":
        func_agregacao = np.mean
        rotulo = "média"
    else:
        raise ValueError("estatistica precisa ser 'mediana' ou 'media'")

    tpr_agregado = func_agregacao(tprs_interpolados, axis=0)
    tpr_agregado[-1] = 1.0
    auc_agregado = func_agregacao([a for _, _, a in curvas_roc])
    auc_desvio = np.std([a for _, _, a in curvas_roc])

    plt.figure(figsize=(7.5, 6.5))
    for fpr_i, tpr_i, auc_i in curvas_roc:
        plt.plot(fpr_i, tpr_i, color="darkorange", alpha=0.15, linewidth=1)

    plt.plot(fpr_grid, tpr_agregado, color="darkorange", linewidth=2.5,
              label=f"ROC {rotulo} (AUC = {auc_agregado:.3f} ± {auc_desvio:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Aleatório (AUC = 0.5)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Taxa de Falsos Positivos (FPR)")
    plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
    plt.title(f"Curva ROC do conjunto de teste ({N_EXECUCOES} execuções)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, nome_arquivo), dpi=150)
    plt.close()
    print(f"[INFO] Curva ROC ({rotulo}) salva em '{OUTPUT_DIR}/{nome_arquivo}' "
          f"(AUC {rotulo} = {auc_agregado:.3f} ± {auc_desvio:.3f})")

    return auc_agregado, auc_desvio


plotar_roc_agregada("curva_roc_multiplas_execucoes.png", estatistica="mediana")
plotar_roc_agregada("curva_roc_multiplas_execucoes_media.png", estatistica="media")


def plotar_matriz_confusao_agregada(nome_arquivo, estatistica="mediana"):
    if estatistica == "mediana":
        func_agregacao = np.median
        rotulo = "mediana"
    elif estatistica == "media":
        func_agregacao = np.mean
        rotulo = "média"
    else:
        raise ValueError("estatistica precisa ser 'mediana' ou 'media'")

    matriz_agregada = func_agregacao(matrizes_confusao, axis=0)

    plt.figure(figsize=(6, 5))
    sns.heatmap(matriz_agregada, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues",
                xticklabels=["casal (0)", "violencia (1)"],
                yticklabels=["casal (0)", "violencia (1)"])
    plt.title(f"Matriz de Confusão {rotulo} ({N_EXECUCOES} execuções) - Teste")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, nome_arquivo), dpi=150)
    plt.close()
    print(f"[INFO] Matriz de confusão {rotulo} salva em '{OUTPUT_DIR}/{nome_arquivo}'")


# Matriz de confusão mediana e média (normalizadas) entre as N execuções
plotar_matriz_confusao_agregada("matriz_confusao_mediana.png", estatistica="mediana")
plotar_matriz_confusao_agregada("matriz_confusao_media.png", estatistica="media")