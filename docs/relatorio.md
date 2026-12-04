# Investigação do Impacto de `n_neighbors` (`K`) no `KNeighborsClassifier` sobre o Dataset Breast Cancer Wisconsin

## 1. Introdução, Modelo e Dataset

### 1.1 Objetivo do Experimento

Este estudo investiga empiricamente como a variação de um único hiperparâmetro controla o equilíbrio entre viés e variância — e, consequentemente, a capacidade de generalização — de um classificador supervisionado. A análise avalia o desempenho do algoritmo **K-Vizinhos Mais Próximos (`KNeighborsClassifier`)** sobre o conjunto de dados **Breast Cancer Wisconsin (Diagnostic)** ao variar `n_neighbors` (`K`) em **9 valores distintos**, utilizando validação cruzada estratificada *5-fold* com padronização por *fold* e registrando as médias de **F1-Score** (métrica principal), **Precisão** e **Recall**. O experimento caracteriza explicitamente três regimes clássicos de aprendizado: **Overfitting**, **Boa Generalização** e **Underfitting**.

### 1.2 Escolha do Modelo e Hiperparâmetro (`n_neighbors`)

O `KNeighborsClassifier` é um classificador não paramétrico baseado em instâncias que atribui o rótulo de uma nova amostra pela votação dos `K` exemplos de treinamento mais próximos no espaço de atributos. Sua complexidade efetiva é inversamente controlada por `n_neighbors` (`K`): valores muito pequenos produzem fronteiras recortadas e alta variância (tendência a *overfitting*), enquanto valores muito grandes suavizam a decisão até aproximar a predição da classe majoritária (tendência a *underfitting*).

Para cobrir toda essa transição sem empates na votação binária, definiu-se em `src/config.py` uma grade de **9 valores ímpares**: `K ∈ {1, 3, 5, 11, 21, 41, 81, 141, 221}`. Essa faixa estende-se de `K = 1` (memorização perfeita do treino) até `K = 221` (quase metade das 455 amostras de treino por *fold*). Todos os demais hiperparâmetros permanecem fixos (`weights="uniform"`, `metric="minkowski"`, `p=2`, equivalente à distância euclidiana), isolando o efeito exclusivo de `n_neighbors`.

### 1.3 Dataset Breast Cancer Wisconsin (Diagnostic)

O experimento utiliza `sklearn.datasets.load_breast_cancer` (`src/data.py`), composto por **569 amostras** descritas por **30 atributos numéricos contínuos** sem valores ausentes (`NaN`), divididos em **212 casos malignos (`0`)** e **357 casos benignos (`1`)**. Como as 30 variáveis possuem escalas bastante distintas (por exemplo, área versus suavidade), a padronização por *fold* é indispensável para a distância euclidiana; além disso, o leve desbalanceamento entre classes (`37,3%` malignos e `62,7%` benignos) justifica o uso de métricas *macro* (`f1_macro`, `precision_macro`, `recall_macro`) para dar peso igual às duas classes.

## 2. Metodologia Experimental

### 2.1 Validação Cruzada 5-Fold Estratificada

Cada valor de `K` é avaliado por validação cruzada estratificada com 5 partições (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). A estratificação preserva a proporção original entre classes em cada *fold* (~455 amostras de treino e ~114 de validação), enquanto `random_state=42` garante comparação justa sobre exatamente os mesmos subconjuntos e reprodutibilidade determinística. A função `cross_validate` utiliza `return_train_score=True` para registrar o F1-Score de treino ao lado da validação.

### 2.2 Padronização via Pipeline e Prevenção de *Data Leakage*

A padronização via `StandardScaler()` (média zero e desvio padrão unitário) é encapsulada em `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(...))])` (`src/experiment.py`). Em cada *fold*, média e desvio padrão são ajustados exclusivamente sobre os 4 *folds* de treino e apenas aplicados ao *fold* de validação, eliminando qualquer vazamento de dados (*data leakage*) — propriedade validada por teste automatizado em `tests/test_pipeline.py`.

### 2.3 Métricas de Avaliação

Para cada `K`, calculam-se as médias nos 5 *folds* de **F1-Score (`f1_macro`)** (métrica principal), **Precisão (`precision_macro`)** e **Recall (`recall_macro`)** em validação, além do desvio padrão do F1-Score de validação e da média do F1-Score de treino. O F1-Score sintetiza o equilíbrio entre falsos positivos e falsos negativos, enquanto Precisão e Recall evidenciam o impacto da vizinhança sobre a detecção da classe minoritária (`malignant`).

## 3. Resultados Experimentais e Análise dos Cenários

### 3.1 Desempenho na Validação Cruzada 5-Fold

A Tabela 1 apresenta os resultados oficiais gerados por `python -m src.run_experiment` e persistidos em `results/metricas_cv.csv` (arredondados a quatro casas decimais):

| `K` (`n_neighbors`) | F1 Validação (`f1_macro`) | Desvio Padrão F1 Val | Precisão Validação | Recall Validação | F1 Treino (`f1_macro`) | Cenário |
|---:|---:|---:|---:|---:|---:|:---|
| **1** | **0.9467** | **0.0225** | **0.9527** | **0.9427** | **1.0000** | **Overfitting** |
| **3** | **0.9637** | **0.0187** | **0.9704** | **0.9590** | **0.9792** | **Boa Generalização** |
| 5 | 0.9599 | 0.0196 | 0.9664 | 0.9553 | 0.9739 | Intermediário |
| 11 | 0.9598 | 0.0156 | 0.9689 | 0.9534 | 0.9715 | Intermediário |
| 21 | 0.9479 | 0.0161 | 0.9621 | 0.9383 | 0.9563 | Intermediário |
| 41 | 0.9534 | 0.0229 | 0.9690 | 0.9434 | 0.9471 | Intermediário |
| 81 | 0.9315 | 0.0244 | 0.9539 | 0.9183 | 0.9339 | Intermediário |
| 141 | 0.9069 | 0.0381 | 0.9364 | 0.8921 | 0.9020 | Intermediário |
| **221** | **0.8383** | **0.0355** | **0.9049** | **0.8181** | **0.8412** | **Underfitting** |

### 3.2 Caracterização dos Três Cenários de Aprendizado

Com base nas métricas analisadas em `src/analysis.py`, os valores exatos de `K` para cada cenário são:

- **Overfitting (`K = 1`):** ao consultar apenas o vizinho mais próximo, o modelo memoriza integralmente os dados de treino (`F1 Treino = 1.0000`), incorporando ruído local. Em validação, o desempenho cai para `F1 = 0.9467` (`Precisão = 0.9527`, `Recall = 0.9427`, `std = 0.0225`), produzindo o maior *gap* treino–validação da grade (`+0.0533`) — assinatura clara de alta variância.
- **Boa Generalização (`K = 3`):** a votação de 3 vizinhos filtra pontos isolados sem perder resolução local, atingindo o **maior F1-Score médio em validação (`0.9637 ± 0.0187`)** e os melhores índices simultâneos de **Precisão (`0.9704`)** e **Recall (`0.9590`)**. O *gap* frente ao treino (`0.9792`) reduz-se mais de três vezes (`+0.0155`), estabelecendo o equilíbrio ideal entre viés e variância.
- **Underfitting (`K = 221`):** com vizinhança próxima à metade do conjunto de treino por *fold*, a fronteira de decisão torna-se excessivamente suavizada, causando queda simultânea em treino (`0.8412`) e validação (`0.8383 ± 0.0355`). O **Recall (`0.8181`)** degrada-se muito mais que a **Precisão (`0.9049`)**, pois vizinhanças muito amplas favorecem a classe majoritária (`benign`, `62,7%`) e elevam falsos negativos em tumores malignos.

## 4. Análise Visual e Conclusão

A Figura 1 ilustra a curva de validação gerada por `src/plotting.py` (`results/curva_validacao_f1.png`), evidenciando o distanciamento inicial entre treino e validação em `K = 1`, o pico de generalização em `K = 3` (mantido em platô estável até `K = 11`) e a queda convergente de ambas as curvas a partir de `K = 81` até o *underfitting* acentuado em `K = 221`.

![Curva de validação do KNN variando n_neighbors](../results/curva_validacao_f1.png)

A Figura 2 (`results/metricas_cv_comparativo.png`) detalha a evolução conjunta de F1-Score, Precisão e Recall médios nos 5 *folds*. Enquanto as três métricas atingem seu máximo simultâneo em `K = 3`, o crescimento de `K` abre progressivamente a distância entre Precisão (`0.9049` em `K = 221`) e Recall (`0.8181` em `K = 221`), confirmando visualmente o viés progressivo em direção à classe majoritária.

![Comparativo de F1-Score, Precisão e Recall médios nos 5 folds](../results/metricas_cv_comparativo.png)

**Conclusão:** a investigação empírica comprova que `n_neighbors` controla diretamente o compromisso viés–variância no KNN. No Breast Cancer Wisconsin com padronização sem *data leakage*, **`K = 1`** caracteriza **Overfitting**, **`K = 3`** proporciona **Boa Generalização** (`F1 = 0.9637`) e **`K = 221`** evidencia **Underfitting** (`F1 = 0.8383`), reforçando a importância da validação cruzada estratificada na escolha criteriosa de hiperparâmetros.
