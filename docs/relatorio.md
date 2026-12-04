# Investigação do Impacto de `n_neighbors` (`K`) no `KNeighborsClassifier` sobre o Dataset Breast Cancer Wisconsin

## 1. Introdução, Modelo e Dataset

### 1.1 Objetivo do Experimento

Este estudo investiga empiricamente como a variação de um único hiperparâmetro controla o equilíbrio entre viés e variância — e, consequentemente, a capacidade de generalização — de um classificador supervisionado. A análise avalia o desempenho do algoritmo **K-Vizinhos Mais Próximos (`KNeighborsClassifier`)** sobre o conjunto de dados **Breast Cancer Wisconsin (Diagnostic)** ao variar `n_neighbors` (`K`) em **9 valores distintos**, utilizando validação cruzada estratificada *5-fold* com padronização por *fold* e registrando as médias de **F1-Score** (métrica principal), **Precisão** e **Recall**. O experimento busca caracterizar explicitamente três regimes clássicos de aprendizado: **Overfitting** (modelo excessivamente sensível a ruído local), **Boa Generalização** (equilíbrio ótimo em validação) e **Underfitting** (modelo excessivamente suavizado e restrito).

### 1.2 Escolha do Modelo e Hiperparâmetro (`n_neighbors`)

O `KNeighborsClassifier` é um classificador não paramétrico baseado em instâncias que atribui o rótulo de uma nova amostra pela votação dos `K` exemplos de treinamento mais próximos no espaço de atributos. Por não construir fronteiras paramétricas globais, sua complexidade efetiva é controlada diretamente por `n_neighbors` (`K`): valores muito pequenos produzem fronteiras altamente recortadas e variância elevada (tendência a *overfitting*), ao passo que valores muito grandes suavizam a região de decisão até aproximar a predição da proporção global da classe majoritária (tendência a *underfitting*).

Para cobrir toda essa transição sem empates na votação binária, definiu-se uma grade de **9 valores ímpares**: `K ∈ {1, 3, 5, 11, 21, 41, 81, 141, 221}`.

Essa faixa estende-se de `K = 1` (complexidade máxima, com memorização perfeita do conjunto de treino) até `K = 221` (quase metade das 455 amostras disponíveis em cada bloco de treino da validação cruzada *5-fold*), garantindo observação clara dos três cenários exigidos. Todos os demais hiperparâmetros do KNN permanecem fixos ao longo do experimento (`weights="uniform"`, `metric="minkowski"`, `p=2`, equivalente à distância euclidiana), assegurando que as variações medidas sejam atribuíveis exclusivamente a `n_neighbors`.

### 1.3 Dataset Breast Cancer Wisconsin (Diagnostic)

O experimento utiliza o conjunto nativo `sklearn.datasets.load_breast_cancer`, composto por **569 amostras** descritas por **30 atributos numéricos contínuos** extraídos de imagens digitalizadas de punção aspirativa por agulha fina de massas mamárias (média, erro padrão e pior valor de 10 características morfológicas nucleares, como raio, textura, perímetro e concavidade). O problema é de classificação binária sem valores ausentes (`NaN`), dividido em **212 casos malignos (`0`)** e **357 casos benignos (`1`)**.

Duas características dos dados orientam diretamente o desenho experimental adotado nas etapas seguintes: primeiro, as 30 variáveis apresentam escalas numéricas bastante distintas (por exemplo, área versus suavidade), tornando obrigatória a padronização via `StandardScaler` ajustada estritamente dentro de cada *fold* de treino; segundo, o leve desbalanceamento entre as classes (`37,3%` malignos e `62,7%` benignos) justifica o uso de `averaging="macro"` (`f1_macro`, `precision_macro`, `recall_macro`) para atribuir peso igual à detecção de tumores malignos e benignos.


## 2. Metodologia Experimental

### 2.1 Validação Cruzada 5-Fold Estratificada

Para avaliar cada valor de `K` sem depender de uma única partição fixa, adota-se validação cruzada estratificada com 5 partições (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). A estratificação preserva em cada *fold* a proporção original entre casos malignos (`37,3%`) e benignos (`62,7%`), enquanto o embaralhamento com semente fixa (`random_state=42`) assegura que todas as configurações de `K` sejam comparadas exatamente sobre os mesmos subconjuntos (cerca de `455` amostras de treino e `114` de validação por iteração), garantindo reprodutibilidade determinística. A chamada ao `cross_validate` habilita `return_train_score=True` para registrar o F1-Score de treino ao lado do de validação, permitindo contrastar memorização e capacidade de generalização.

### 2.2 Padronização via Pipeline e Prevenção de *Data Leakage*

Como o KNN classifica amostras com base na distância euclidiana (`metric="minkowski"`, `p=2`), variáveis com magnitudes maiores dominariam o cálculo de proximidade na ausência de padronização. A normalização via `StandardScaler()` (média zero e desvio padrão unitário) é encapsulada dentro de `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(...))])` em `src/experiment.py`. Dessa forma, em cada uma das 5 iterações da validação cruzada, os parâmetros de escala são ajustados exclusivamente sobre os 4 *folds* de treinamento e apenas aplicados ao *fold* de validação, eliminando qualquer vazamento de dados (*data leakage*).

### 2.3 Métricas de Avaliação

Para cada `K`, calculam-se as médias nos 5 *folds* de **F1-Score (`f1_macro`)**, **Precisão (`precision_macro`)** e **Recall (`recall_macro`)** em validação, além do desvio padrão do F1-Score de validação e da média do F1-Score de treino. O **F1-Score médio** atua como métrica principal por sintetizar o equilíbrio entre falsos positivos e falsos negativos, enquanto o uso de `averaging="macro"` atribui peso idêntico às classes `malignant` e `benign`. Precisão e Recall médios complementam a análise diagnóstica ao evidenciar o custo entre alarmes falsos e tumores malignos não detectados.


## 3. Resultados Experimentais e Análise dos Cenários

### 3.1 Desempenho na Validação Cruzada 5-Fold

A Tabela 1 consolida os resultados obtidos pela execução oficial (`python -m src.run_experiment`, registrados em `results/metricas_cv.csv`, arredondados a quatro casas decimais) ao longo dos 9 valores de `K`:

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

Com base nas métricas observadas em `src/analysis.py`, apontam-se explicitamente os valores de `K` correspondentes a cada regime:

- **Overfitting (`K = 1`):** ao consultar apenas o vizinho mais próximo, o classificador memoriza integralmente cada subconjunto de treinamento (`F1 Treino = 1.0000`), inclusive exemplos ruidosos na fronteira entre tumores malignos e benignos. Em validação, porém, o desempenho recua para `F1 = 0.9467` (`Precisão = 0.9527`, `Recall = 0.9427`, `std = 0.0225`), produzindo o maior *gap* positivo entre treino e validação de toda a grade (`+0.0533`), assinatura clássica de alta variância.
- **Boa Generalização (`K = 3`):** a agregação por votação de 3 vizinhos elimina a sensibilidade a pontos isolados sem perder resolução local, alcançando o **maior F1-Score médio de validação (`0.9637`, `std = 0.0187`)**, acompanhado simultaneamente pelos maiores índices de **Precisão (`0.9704`)** e **Recall (`0.9590`)**. O *gap* em relação ao treino (`0.9792`) cai mais de três vezes frente a `K = 1` (`+0.0155`), confirmando o equilíbrio ótimo entre viés e variância (seguido de perto por `K = 5` e `K = 11`, com `F1` de `0.9599` e `0.9598`).
- **Underfitting (`K = 221`):** ao considerar quase metade das `455` amostras de treinamento de cada *fold*, a vizinhança torna-se excessivamente ampla e suavizada. Há queda severa e simultânea em treino (`F1 = 0.8412`) e validação (`F1 = 0.8383`, `std = 0.0355`), caracterizando alto viés. Destaca-se a deterioração acentuada do **Recall (`0.8181`)** frente à **Precisão (`0.9049`)**: sob vizinhanças muito extensas, a classe majoritária (`benign`, `62,7%`) passa a dominar a votação, elevando falsos negativos na classe minoritária (`malignant`).

