# Classificador LeNet-5 — Detecção de Violência

Classificador de imagens baseado na arquitetura **LeNet-5** (adaptada com Batch
Normalization e Dropout) para distinguir cenas de **casal** (comportamento
não violento) de cenas de **violência**, usando TensorFlow/Keras.

O script executa múltiplos treinamentos independentes (com divisões
treino/validação/teste diferentes a cada execução), agrega os resultados e
gera gráficos estatísticos (mediana e média) de accuracy, loss, curva ROC e
matriz de confusão.

## Estrutura do projeto

```
.
├── classificador_lenet_violencia.py   # script principal
├── requirements.txt                   # dependências Python
├── input/
│   ├── casal/                         # imagens da classe 0 (não violência)
│   └── violencia/                     # imagens da classe 1 (violência)
└── resultados_multiplas_execucoes/    # saída gerada pelo script (criada automaticamente)
```

## Requisitos

- Python 3.9+
- Dependências listadas em `requirements.txt`:
  - tensorflow >= 2.12
  - scikit-learn >= 1.2
  - matplotlib >= 3.7
  - seaborn >= 0.12
  - opencv-python >= 4.7
  - numpy >= 1.23

### Instalação

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Dataset

Coloque as imagens (`.jpg`, `.jpeg` ou `.png`) nas pastas:

- `input/casal/` — label `0`
- `input/violencia/` — label `1`

Cada imagem é convertida para escala de cinza, suavizada com um filtro
Gaussiano e redimensionada para 32x32 pixels antes do treinamento.

## Como executar

```bash
python classificador_lenet_violencia.py
```

O número de execuções independentes é controlado pela constante
`N_EXECUCOES` no início do script (padrão: 5). Em cada execução:

1. O dataset é dividido em treino (70%), validação (15%) e teste (15%),
   de forma estratificada e sem seed fixa.
2. O conjunto de treino passa por *data augmentation* (rotação, deslocamento,
   zoom, shear, flip horizontal e variação de brilho), multiplicando o
   dataset pelo fator `AUGMENTATION_FACTOR`.
3. Um modelo LeNet-5 é treinado com `EarlyStopping` (monitorando `val_loss`).
4. O modelo é avaliado no conjunto de teste (accuracy, precisão, recall, F1,
   AUC e matriz de confusão).

## Saídas geradas

Todos os arquivos são salvos em `resultados_multiplas_execucoes/`:

| Arquivo | Descrição |
|---|---|
| `resultados_todas_execucoes.csv` | Métricas de teste de cada execução individual |
| `resumo_estatistico.csv` / `.txt` | Mediana, média, desvio padrão, mínimo e máximo das métricas |
| `grafico_accuracy_multiplas_execucoes.png` | Accuracy por época (curvas individuais + **mediana**) |
| `grafico_accuracy_multiplas_execucoes_media.png` | Accuracy por época (curvas individuais + **média**) |
| `grafico_loss_multiplas_execucoes.png` | Loss por época (curvas individuais + **mediana**) |
| `grafico_loss_multiplas_execucoes_media.png` | Loss por época (curvas individuais + **média**) |
| `curva_roc_multiplas_execucoes.png` | Curva ROC agregada (**mediana** + AUC) |
| `curva_roc_multiplas_execucoes_media.png` | Curva ROC agregada (**média** + AUC) |
| `matriz_confusao_mediana.png` | Matriz de confusão normalizada (**mediana** das execuções) |
| `matriz_confusao_media.png` | Matriz de confusão normalizada (**média** das execuções) |

## Configurações principais

Ajustáveis no topo de `classificador_lenet_violencia.py`:

| Constante | Descrição | Padrão |
|---|---|---|
| `N_EXECUCOES` | Número de treinamentos independentes | 5 |
| `IMG_SIZE` | Tamanho (px) para o resize das imagens | 32 |
| `BATCH_SIZE` | Tamanho do batch de treinamento | 32 |
| `EPOCHS` | Número máximo de épocas por execução | 60 |
| `AUGMENTATION_FACTOR` | Fator de multiplicação do dataset via augmentation | 5 |

## Licença
Este projeto é disponibilizado para fins acadêmicos e educacionais.