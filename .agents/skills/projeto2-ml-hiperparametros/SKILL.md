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
- Plano sequencial da equipe (`T1 → T2 → T3 → T4`): [../../../docs/plano-equipe-tasks.md](../../../docs/plano-equipe-tasks.md)
- Enunciado original: [../../../Projetos para a 2a VA.md](../../../Projetos%20para%20a%202a%20VA.md)
- Critérios e baseline `PT-xx`: [./references/criterios-projeto2.md](./references/criterios-projeto2.md)
- Padrões técnicos Python / Scikit-learn / Testes / Entrega: [./references/padroes-tecnicos.md](./references/padroes-tecnicos.md)

## Fluxo Sequencial Obrigatório (`T1 → T2 → T3 → T4`)
1. **GATE_DOD:** aprovar `loops/loop-01-experimento-ml/01-spec-refinada.md` e `02-definicao-de-pronto.md` antes de iniciar `T1`.
2. **Ordem estrita:** `T1` (setup + dados) → merge na `main` → `T2` (experimento 5-fold + `results/metricas_cv.csv`) → merge na `main` → `T3` (2 gráficos PNG em `results/`) → merge na `main` → `T4` (`README.md`, `docs/relatorio.md/.pdf` 2–3 páginas, `docs/roteiro-video.md`).
3. **Verificação por task:** rodar `ruff check`, `ruff format --check` e `pytest -v` (e `python -m src.run_experiment` a partir de `T2`) antes de integrar na `main`.
4. **Entrega didática:** resumir o que foi feito, justificativa metodológica, evidências, riscos para revisão e recomendação de modelo Gemini para a próxima task.
