# Spec — Experimento KNN (`n_neighbors`) no Dataset Breast Cancer (Projeto 2 · 2ª VA)

> Escopo estritamente alinhado a [Projetos para a 2a VA.md](../Projetos%20para%20a%202a%20VA.md), com execução sequencial **T1 → T2 → T3** (conforme [../docs/plano-equipe-tasks.md](../docs/plano-equipe-tasks.md)).

## 1. Objetivo

Implementar um pipeline enxuto, reproduzível e testado em Python + Scikit-learn para investigar o impacto de **`n_neighbors` (`K`)** (em **7 a 10 valores distintos**) no **`KNeighborsClassifier`** sobre o dataset **Breast Cancer Wisconsin** (`load_breast_cancer`), usando **validação cruzada 5-fold** e capturando claramente **Overfitting**, **Boa Generalização** e **Underfitting**.

## 2. Configuração Experimental Definida

- **Modelo (`sklearn`):** `KNeighborsClassifier`
- **Hiperparâmetro principal variável:** `n_neighbors` (`K`)
- **Hiperparâmetros fixos:** `weights="uniform"`, `metric="minkowski"`, `p=2`
- **Dataset:** `sklearn.datasets.load_breast_cancer` (`569` amostras, `30` atributos, `2` classes)
- **Pré-processamento obrigatório:** `StandardScaler()` dentro de `Pipeline` por fold
- **Esquema de CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`

### Pontos finais para fechar no `GATE_DOD`
1. **Faixa exata de `K` (7 a 10 valores):** proposta inicial de **9 valores ímpares** `[1, 3, 5, 11, 21, 41, 81, 141, 221]`.
2. **Averaging das métricas:** `f1_macro` / `precision_macro` / `recall_macro` (recomendado) ou `f1` / `precision` / `recall` binário.

## 3. Entradas (`CE-xx`)

| ID | Campo | Tipo | Obrigatório | Regras conhecidas |
|---|---|---|---|---|
| CE-01 | `k_values` | `tuple[int, ...]` | Sim | Entre **7 e 10** inteiros únicos `>= 1` e menores que o tamanho de treino por fold. |
| CE-02 | `n_splits` | `int` | Não (padrão `5`) | Inteiro `>= 2` (fixado em `5` no experimento oficial). |
| CE-03 | `random_state` | `int` | Não (padrão `42`) | Inteiro `>= 0` fixo para reprodutibilidade. |

## 4. Comportamento Esperado (`RN-xx` e `FL-xx`)

- **RN-01 (Escopo único):** apenas `KNeighborsClassifier` variando `n_neighbors` no `load_breast_cancer`; demais parâmetros fixos.
- **RN-02 (Zero Data Leakage):** `StandardScaler` roda exclusivamente dentro de `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])` dentro do `cross_validate`.
- **RN-03 (5-Fold CV estratificada):** usar `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` com `return_train_score=True`.
- **RN-04 (Métricas nos 5 folds):** para cada `K`, calcular médias de **F1-Score** (métrica principal + desvio padrão), **Precisão** e **Recall** na validação, além do **F1-Score médio de treino**.
- **RN-05 (Classificação dos 3 cenários):** apontar explicitamente os valores exatos de `K` correspondentes a **Overfitting** (`K` pequeno), **Boa Generalização** (`K` intermediário) e **Underfitting** (`K` grande).
- **FL-01 (Execução principal):** valida config → carrega dataset → executa 5-fold CV → classifica os 3 cenários → imprime tabela e salva `results/metricas_cv.csv` → gera os 2 gráficos PNG em `results/`.
- **FL-02 (Erro de entrada):** `k_values` fora do intervalo 7–10, com duplicatas ou valores inválidos dispara `ValueError` claro sem gerar arquivos parciais.

## 5. Saídas (`CS-xx`)

- **CS-01 (Sucesso):**
  - Tabela impressa no terminal e salva em `results/metricas_cv.csv` (`k`, `f1_val_mean`, `f1_val_std`, `precision_val_mean`, `recall_val_mean`, `f1_train_mean`, `cenario`);
  - Dois gráficos em `results/`:
    - `results/curva_validacao_f1.png` (F1 Treino vs. Validação ± std destacando os 3 cenários);
    - `results/metricas_cv_comparativo.png` (F1-Score, Precisão e Recall médios em validação por `K`).
- **CS-02 (Erro):** `ValueError` descritivo para parâmetros inválidos.

## 6. Restrições e Estrutura do Produto (Sequencial `T1 → T2 → T3 → T4`)

- **Stack:** Python 3.12+, `scikit-learn`, `pandas`, `matplotlib`, `pytest`, `ruff`.
- **Arquivos (todos os 4 blocos implementam código + testes):**
  - **#1 (`T1`):** `pyproject.toml`, `src/config.py`, `src/data.py`, `tests/test_data.py`
  - **#2 (`T2`):** `src/experiment.py`, `tests/test_experiment.py`
  - **#3 (`T3`):** `src/analysis.py`, `src/run_experiment.py`, `tests/test_analysis.py`
  - **#4 (`T4`):** `src/plotting.py`, `tests/test_plotting.py` (+ integração no CLI)

## 7. Fora de Escopo

- Qualquer modelo ou dataset fora de `KNeighborsClassifier` + `load_breast_cancer`.
- Análises exploratórias extras não exigidas no enunciado.
- Os critérios do relatório (2–3 páginas), roteiro de vídeo e `README.md` (distribuídos entre `#1`–`#4`, com `README.md` e exportação final de `docs/relatorio.pdf` na `#4`) estão detalhados em [02-relatorio-e-video-spec.md](./02-relatorio-e-video-spec.md).
