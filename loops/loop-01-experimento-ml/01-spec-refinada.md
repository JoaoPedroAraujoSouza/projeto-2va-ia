# Spec Refinada — loop-01-experimento-ml

> Status: **Pronta para revisão no `GATE_DOD`** (congelar após aprovação do grupo/revisor antes de iniciar `T1`).
> Execução: **estritamente sequencial e balanceada (`#1 T1 → #2 T2 → #3 T3 → #4 T4`)** · **Escopo fechado** a `Projetos para a 2a VA.md`.

## 1. Objetivo e Escopo
Construir o pipeline enxuto em Python (`T1 → T2 → T3 → T4`) para investigar o efeito de **`n_neighbors` (`K`)** no **`KNeighborsClassifier`** sobre o dataset **`load_breast_cancer`** com validação cruzada **5-fold estratificada**, gerando `results/metricas_cv.csv` e 2 gráficos que evidenciem **Overfitting**, **Boa Generalização** e **Underfitting**. Cada issue implementa código + testes + sua parte de `docs/relatorio.md` e `docs/roteiro-video.md` (com `README.md` e PDF final na `T4`).

## 2. Parâmetros do Experimento (Proposta para Aprovação no `GATE_DOD`)

| Item | Definição proposta | Status |
|---|---|---|
| Modelo | `KNeighborsClassifier(weights="uniform", metric="minkowski", p=2)` | Travado pelo grupo |
| Dataset | `load_breast_cancer` (`569` amostras, `30` atributos, `2` classes) | Travado pelo grupo |
| Pré-processamento | `StandardScaler()` dentro de `Pipeline` por fold | Obrigatório (anti-leakage) |
| Validação cruzada | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Obrigatório (5-fold) |
| Faixa sugerida de `K` (9 valores) | `[1, 3, 5, 11, 21, 41, 81, 141, 221]` | **Confirmar no GATE_DOD** |
| Averaging das métricas | `f1_macro`, `precision_macro`, `recall_macro` | **Confirmar no GATE_DOD** (`macro` vs `binary`) |

## 3. Contratos (`CE`, `RN`, `FL`, `CS`)

### Contratos de Entrada (`CE-xx`)
- `CE-01`: `k_values` — tupla com **7 a 10** inteiros únicos `>= 1` e `< tamanho_minimo_treino_fold`.
- `CE-02`: `n_splits` — inteiro `>= 2` (fixado em `5` no experimento oficial).
- `CE-03`: `random_state` — inteiro `>= 0` (fixado em `42`).

### Regras de Negócio (`RN-xx`)
- `RN-01`: Apenas `n_neighbors` varia; demais hiperparâmetros do KNN permanecem fixos.
- `RN-02`: `StandardScaler` roda exclusivamente dentro do `Pipeline` em cada fold (zero *data leakage*).
- `RN-03`: Avaliação via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` com `return_train_score=True`.
- `RN-04`: Coletar médias nos 5 folds de **F1-Score** (principal + desvio padrão), **Precisão** e **Recall** na validação, além do **F1-Score médio de treino**.
- `RN-05`: Apontar explicitamente os valores exatos de `K` para **Overfitting**, **Boa Generalização** e **Underfitting**.

### Fluxos Lógicos (`FL-xx`)
- `FL-01`: Valida configuração (`T1`) → carrega Breast Cancer (`T1`) → executa 5-fold CV e salva `results/metricas_cv.csv` (`T2`) → gera os 2 gráficos PNG em `results/` (`T3`).
- `FL-02`: Qualquer entrada inválida em `CE-01..03` levanta `ValueError` antes de rodar CV ou gravar arquivos.

### Contratos de Saída (`CS-xx`)
- `CS-01`: Tabela no terminal + `results/metricas_cv.csv` + `results/curva_validacao_f1.png` + `results/metricas_cv_comparativo.png`.
- `CS-02`: `ValueError` descritivo em entradas inválidas.

## 4. Comandos Técnicos do Loop
| Etapa | Comando |
|---|---|
| Lint | `ruff check src tests` |
| Formatação | `ruff format --check src tests` |
| Testes | `pytest -v` |
| Smoke | `python -m src.run_experiment` |
