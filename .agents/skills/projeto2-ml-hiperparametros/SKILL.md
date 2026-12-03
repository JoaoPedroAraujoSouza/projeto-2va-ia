---
name: projeto2-ml-hiperparametros
description: >-
  Referência técnica e metodológica condensada para o Projeto 2 da 2ª VA de IA
  (KNeighborsClassifier variando n_neighbors no dataset Breast Cancer Wisconsin com
  validação cruzada 5-fold, em fluxo sequencial T1 -> T2 -> T3 -> T4 e escopo fechado).
  Ativar ao planejar, refinar specs, implementar tasks T1-T4, revisar código/testes,
  analisar underfitting/overfitting ou produzir o relatório.
---

# Projeto 2 — KNN (`n_neighbors`) no Breast Cancer Wisconsin

Use esta skill como fonte única condensada do projeto.

## Decisões Fechadas do Grupo & Escopo Estrito
- **Modelo:** `sklearn.neighbors.KNeighborsClassifier` (`weights="uniform"`, `metric="minkowski"`, `p=2`)
- **Hiperparâmetro principal:** `n_neighbors` (`K` — 7 a 10 valores distintos)
- **Dataset:** `sklearn.datasets.load_breast_cancer` (569 amostras, 30 atributos, classificação binária)
- **Pré-processamento obrigatório:** `StandardScaler()` dentro de `Pipeline` em cada fold (zero *data leakage*).
- **Métricas exigidas:** **F1-Score médio** (principal) + **Precisão média** + **Recall médio** em **5-fold CV estratificada** (`return_train_score=True` no F1 para evidenciar *overfitting* vs. *underfitting*).
- **Escopo fechado:** não adicionar modelos extras, datasets extras, análises exploratórias paralelas ou formatos redundantes fora do exigido em `Projetos para a 2a VA.md`.

## Referências
- Plano sequencial da equipe (`#1 T1 → #2 T2 → #3 T3 → #4 T4`): [../../../docs/plano-equipe-tasks.md](../../../docs/plano-equipe-tasks.md)
- Enunciado original: [../../../Projetos para a 2a VA.md](../../../Projetos%20para%20a%202a%20VA.md)
- Critérios e baseline `PT-xx`: [./references/criterios-projeto2.md](./references/criterios-projeto2.md)
- Padrões técnicos Python / Scikit-learn / Testes / Entrega: [./references/padroes-tecnicos.md](./references/padroes-tecnicos.md)

## Fluxo Sequencial e Balanceado (`#1 → #2 → #3 → #4`)
1. **GATE_DOD:** aprovar `loops/loop-01-experimento-ml/01-spec-refinada.md` e `02-definicao-de-pronto.md` antes de iniciar `#1 (T1)`.
2. **Ordem estrita (cada bloco implementa código + testes + sua seção de relatório e vídeo):**
   - `#1 (T1)`: `pyproject.toml`, `src/config.py`, `src/data.py`, `tests/test_data.py` + Seção 1 (`docs/relatorio.md`) + Bloco 1 (`docs/roteiro-video.md`).
   - `#2 (T2)`: `src/experiment.py`, `tests/test_experiment.py` + Seção 2 (`docs/relatorio.md`) + Bloco 2 (`docs/roteiro-video.md`).
   - `#3 (T3)`: `src/analysis.py`, `src/run_experiment.py`, `tests/test_analysis.py` (`results/metricas_cv.csv`) + Seção 3 (`docs/relatorio.md`) + Bloco 3 (`docs/roteiro-video.md`).
   - `#4 (T4)`: `src/plotting.py`, `tests/test_plotting.py`, integração no CLI (2 PNGs em `results/`) + `README.md` + Seção 4 + `docs/relatorio.pdf` (2–3 páginas) + Bloco 4 (`docs/roteiro-video.md`).
3. **Verificação por task:** rodar `ruff check`, `ruff format --check` e `pytest -v` (e `python -m src.run_experiment` a partir de `#3`) antes de integrar na `main`.
