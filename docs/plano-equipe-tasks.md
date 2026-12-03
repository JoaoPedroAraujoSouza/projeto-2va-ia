# Plano de Trabalho da Equipe (4 Pessoas · Sequencial e Equilibrado) — Projeto 2 (2ª VA)

> **Decisões travadas pelo grupo:**
> - **Modelo:** `KNeighborsClassifier` (KNN) — parâmetros secundários fixos (`weights="uniform"`, `metric="minkowski"`, `p=2`)
> - **Hiperparâmetro investigado:** `n_neighbors` (`K` — 7 a 10 valores distintos)
> - **Dataset:** `sklearn.datasets.load_breast_cancer` (**Breast Cancer Wisconsin**, 569 amostras, 30 atributos, 2 classes)
> - **Avaliação:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` + `StandardScaler` em `Pipeline` + médias de **F1-Score**, **Precisão** e **Recall**
> - **Escopo fechado:** atender estritamente ao enunciado em [Projetos para a 2a VA.md](../Projetos%20para%20a%202a%20VA.md).
> - **Equilíbrio entre os 4 blocos:** **todas as 4 issues implementam código Python + testes**, além da **sua própria seção de `docs/relatorio.md` e do seu bloco em `docs/roteiro-video.md`**; o `README.md` e a exportação final de `docs/relatorio.pdf` ficam na **T4**.

---

## 1. Fluxo Sequencial (`T1 → T2 → T3 → T4`)

As tasks são executadas **uma seguida da outra (sem paralelismo)** e ficam **sem atribuição prévia** nas Issues do GitHub — cada integrante escolhe um bloco e se atribui na issue correspondente.

```mermaid
flowchart LR
    GATE[GATE_DOD aprovado] --> T1[Issue #1 · T1<br/>Setup, Config & Dataset + Parte 1]
    T1 --> T2[Issue #2 · T2<br/>Pipeline KNN & CV 5-Fold + Parte 2]
    T2 --> T3[Issue #3 · T3<br/>Análise 3 Cenários, CSV & CLI + Parte 3]
    T3 --> T4[Issue #4 · T4<br/>Gráficos, README, PDF Final + Parte 4]
```

| Ordem | Issue | Branch Git | Depende de | Código + Testes | Relatório / Vídeo / Docs |
|---|---|---|---|---|---|
| 1ª | **#1 (`T1`)** | `feature/t1-setup-e-dados` | `GATE_DOD` aprovado | `pyproject.toml`, `src/__init__.py`, `src/config.py`, `src/data.py`, `tests/test_data.py` | `docs/relatorio.md` (Seção 1) + `docs/roteiro-video.md` (Bloco 1) |
| 2ª | **#2 (`T2`)** | `feature/t2-experimento-cv` | **#1 na `main`** | `src/experiment.py`, `tests/test_experiment.py` | `docs/relatorio.md` (Seção 2) + `docs/roteiro-video.md` (Bloco 2) |
| 3ª | **#3 (`T3`)** | `feature/t3-analise-e-cli` | **#2 na `main`** | `src/analysis.py`, `src/run_experiment.py`, `tests/test_analysis.py` (+ `results/metricas_cv.csv`) | `docs/relatorio.md` (Seção 3) + `docs/roteiro-video.md` (Bloco 3) |
| 4ª | **#4 (`T4`)** | `feature/t4-graficos-e-fechamento` | **#3 na `main`** | `src/plotting.py`, `tests/test_plotting.py`, integração em `src/run_experiment.py` (+ 2 PNGs em `results/`) | `README.md` + `docs/relatorio.md` (Seção 4) + `docs/relatorio.pdf` (2–3p) + `docs/roteiro-video.md` (Bloco 4) |

---

## 2. Escopo e Critérios de Passagem por Bloco

### 1ª Etapa — Issue #1 (`T1`): Setup, Configuração & Dataset + Parte 1
- **Código:** `pyproject.toml` (`scikit-learn`, `pandas`, `matplotlib`, `pytest`, `ruff`), `src/config.py` (parâmetros travados no `GATE_DOD` + validações `CE-01..03`), `src/data.py` (`load_breast_cancer`, `569 × 30`, sem `NaN`) e `tests/test_data.py`.
- **Relatório e vídeo:** Seção 1 de `docs/relatorio.md` (Introdução, escolha do KNN + `n_neighbors` e descrição do Breast Cancer) + Bloco 1 de `docs/roteiro-video.md`.
- **Libera #2 quando:** `ruff`, `pytest` verdes e PR integrado na `main`.

### 2ª Etapa — Issue #2 (`T2`): Pipeline Anti-Leakage & CV 5-Fold + Parte 2
- **Pré-requisito:** `git pull origin main` com **#1** integrada.
- **Código:** `src/experiment.py` (`Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])`, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_validate(..., return_train_score=True)` retornando médias/desvios de F1-Score, Precisão, Recall e F1 de treino) e `tests/test_experiment.py` (incluindo teste anti-leakage e determinismo).
- **Relatório e vídeo:** Seção 2 de `docs/relatorio.md` (Metodologia: 5-fold CV, `StandardScaler` no `Pipeline`, definição das métricas) + Bloco 2 de `docs/roteiro-video.md`.
- **Libera #3 quando:** `ruff`, `pytest` verdes e PR integrado na `main`.

### 3ª Etapa — Issue #3 (`T3`): Análise dos 3 Cenários, CSV & CLI + Parte 3
- **Pré-requisito:** `git pull origin main` com **#2** integrada.
- **Código:** `src/analysis.py` (identificação dos valores exatos de `K` para **Overfitting**, **Boa Generalização** e **Underfitting** + exportação de `results/metricas_cv.csv`), `src/run_experiment.py` (CLI `python -m src.run_experiment` imprimindo tabela e salvando CSV) e `tests/test_analysis.py`.
- **Relatório e vídeo:** Seção 3 de `docs/relatorio.md` (Resultados: tabela completa fiel ao CSV e apontamento explícito dos 3 cenários) + Bloco 3 de `docs/roteiro-video.md`.
- **Libera #4 quando:** `ruff`, `pytest` e `python -m src.run_experiment` verdes gerando `results/metricas_cv.csv`, PR integrado na `main`.

### 4ª Etapa — Issue #4 (`T4`): Gráficos, README, PDF Final + Parte 4
- **Pré-requisito:** `git pull origin main` com **#3** integrada (`results/metricas_cv.csv` disponível).
- **Código:** `src/plotting.py` (gera `results/curva_validacao_f1.png` e `results/metricas_cv_comparativo.png`), integração em `src/run_experiment.py` e `tests/test_plotting.py`.
- **Relatório, vídeo e README:** atualizar `README.md` com instruções de execução; adicionar Seção 4 de `docs/relatorio.md` (Análise Visual com os 2 gráficos + Conclusão) e exportar `docs/relatorio.pdf` conferindo **2 a 3 páginas**; adicionar Bloco 4 de `docs/roteiro-video.md`.
- **Conclui o projeto quando:** `ruff`, `pytest`, `python -m src.run_experiment` verdes, `docs/relatorio.pdf` com 2–3 páginas e PR integrado na `main`.

---

## 3. Guia Rápido de Modelos Gemini por Etapa
- **Fechamento do `GATE_DOD` e revisão crítica final:** `Gemini 4 Hydrogen (High)`
- **Execução sequencial de `#1` → `#2` → `#3` → `#4`:** `Gemini 4 Neon` ou `Gemini 4 Carbon` (`Medium` / `High`)
- **Ajustes simples de formatação e lint:** `Gemini 4 Carbon` (`Low`)
