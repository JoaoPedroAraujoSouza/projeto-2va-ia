# Padrões Técnicos do Projeto 2 (Python + Scikit-learn · Escopo Fechado)

## 1. Stack e Estrutura de Pastas
- **Linguagem / Runtime:** Python `3.12+` (com ambiente virtual `.venv/`).
- **Bibliotecas essenciais:** `scikit-learn`, `pandas`, `matplotlib`, `pytest`, `ruff`.
- **Organização do repositório:**
  - `src/` — código enxuto do experimento (`config.py`, `data.py`, `experiment.py`, `plotting.py`, `run_experiment.py`).
  - `tests/` — testes objetivos (`test_data.py`, `test_experiment.py`, `test_plotting.py`) referenciando IDs (`CE`, `RN`, `FL`, `CS`, `DOD`).
  - `results/` — `metricas_cv.csv`, `curva_validacao_f1.png` e `metricas_cv_comparativo.png`.
  - `docs/` — `plano-equipe-tasks.md`, `relatorio.md`, `relatorio.pdf` (2–3 páginas) e `roteiro-video.md`.
  - `specs/` e `loops/` — especificações e DoDs do fluxo.

## 2. Rigor Metodológico de ML (KNN + Breast Cancer)
- **Zero Data Leakage:** `StandardScaler()` obrigatoriamente dentro de `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])` passado ao `cross_validate`.
- **Validação Cruzada 5-Fold:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Métricas (média nos 5 folds):** **F1-Score** (principal + desvio padrão), **Precisão** e **Recall** na validação + **F1-Score médio de treino** (`return_train_score=True`) para comprovar *Overfitting* (`K` pequeno), *Boa Generalização* (`K` intermediário) e *Underfitting* (`K` grande).
- **Reprodutibilidade:** `random_state=42` centralizado em `src/config.py`.

## 3. Comandos de Verificação
- **Lint e formatação:** `ruff check src tests` e `ruff format --check src tests`
- **Testes:** `pytest -v`
- **Execução real (smoke):** `python -m src.run_experiment`

## 4. Entregáveis Finais (Escopo Estrito)
- **Código:** `src/` + `tests/` reproduzíveis.
- **Relatório (2 a 3 páginas):** `docs/relatorio.md` + `docs/relatorio.pdf` com tabela fiel a `results/metricas_cv.csv`, os 2 gráficos de `results/` e justificativa dos 3 cenários apontando o `K` exato de cada um.
- **Vídeo:** gravação guiada por `docs/roteiro-video.md` explicando o código real e os resultados.
