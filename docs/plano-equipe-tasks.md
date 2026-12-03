# Plano de Trabalho da Equipe (4 Pessoas) — Projeto 2 (2ª VA)

> **Decisões travadas pelo grupo:**
> - **Modelo:** `KNeighborsClassifier` (KNN) — parâmetros secundários fixos (`weights="uniform"`, `metric="minkowski"`, `p=2`)
> - **Hiperparâmetro investigado:** `n_neighbors` (`K` — 7 a 10 valores distintos)
> - **Dataset:** `sklearn.datasets.load_breast_cancer` (**Breast Cancer Wisconsin**, 569 amostras, 30 atributos, 2 classes)
> - **Avaliação:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` + `StandardScaler` em `Pipeline` + médias de **F1-Score**, **Precisão** e **Recall**
> - **Escopo fechado:** entregar estritamente o que é exigido em [Projetos para a 2a VA.md](../Projetos%20para%20a%202a%20VA.md) (código Python/Scikit-learn, relatório de 2–3 páginas e vídeo explicando o código).

---

## 1. Fluxo Sequencial da Equipe (`T1 → T2 → T3 → T4`)

As tasks são executadas **uma seguida da outra (sem paralelismo)**: cada integrante só inicia sua task após a task anterior ser concluída, validada e integrada na branch `main`.

```mermaid
flowchart LR
    GATE[GATE_DOD aprovado] --> T1[Pessoa 1 · Task T1<br/>Setup, Config & Dados]
    T1 --> T2[Pessoa 2 · Task T2<br/>Experimento KNN 5-Fold CV]
    T2 --> T3[Pessoa 3 · Task T3<br/>Gráficos dos Resultados]
    T3 --> T4[Pessoa 4 · Task T4<br/>Relatório 2-3p & Roteiro de Vídeo]
```

| Ordem | Task | Responsável | Branch Git | Depende de | Arquivos da Task |
|---|---|---|---|---|---|
| 1ª | **T1** | Pessoa 1 | `feature/t1-setup-e-dados` | `GATE_DOD` aprovado | `pyproject.toml`, `src/__init__.py`, `src/config.py`, `src/data.py`, `tests/test_data.py` |
| 2ª | **T2** | Pessoa 2 | `feature/t2-experimento-cv` | **T1 na `main`** | `src/experiment.py`, `src/run_experiment.py`, `tests/test_experiment.py` |
| 3ª | **T3** | Pessoa 3 | `feature/t3-graficos` | **T2 na `main`** | `src/plotting.py`, `tests/test_plotting.py` |
| 4ª | **T4** | Pessoa 4 | `feature/t4-relatorio-e-video` | **T3 na `main`** | `README.md`, `docs/relatorio.md`, `docs/relatorio.pdf`, `docs/roteiro-video.md` |

---

## 2. Escopo Estrito e Critérios de Passagem por Task

### 1ª Etapa — Task T1: Setup, Configuração & Dados (Pessoa 1)
- **O que fazer:**
  1. Criar `pyproject.toml` apenas com as dependências necessárias (`scikit-learn`, `pandas`, `matplotlib`, `pytest`, `ruff`).
  2. Criar `src/config.py` com as constantes travadas no `GATE_DOD`: lista de 7–10 valores de `K`, `n_splits=5`, `random_state=42`, parâmetros fixos do KNN e métrica de *averaging*, com validação de entrada (`CE-01..03`).
  3. Criar `src/data.py` para carregar `load_breast_cancer` retornando `X`, `y`, `feature_names` e `target_names`.
  4. Criar `tests/test_data.py` validando carga do dataset (`569 × 30`, sem `NaN`) e validação da configuração.
- **Critério para liberar T2:** `ruff check`, `ruff format --check` e `pytest` verdes, PR/merge na `main`.

### 2ª Etapa — Task T2: Motor de Experimentação KNN 5-Fold CV (Pessoa 2)
- **Pré-requisito:** `git pull origin main` contendo **T1** concluída.
- **O que fazer:**
  1. Em `src/experiment.py`, construir `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])` e rodar `cross_validate` com `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` e `return_train_score=True`.
  2. Calcular, para cada `K` configurado em `src/config.py`, as médias nos 5 folds de **F1-Score** (principal + desvio padrão), **Precisão** e **Recall** (validação) e **F1-Score de treino** (para caracterizar *overfitting* vs. *underfitting*).
  3. Identificar os valores exatos de `K` correspondentes a **Overfitting**, **Boa Generalização** e **Underfitting**.
  4. Criar `src/run_experiment.py` (CLI) que executa o experimento, imprime a tabela no terminal e salva `results/metricas_cv.csv` com as colunas: `k`, `f1_val_mean`, `f1_val_std`, `precision_val_mean`, `recall_val_mean`, `f1_train_mean`, `cenario`.
  5. Criar `tests/test_experiment.py` cobrindo execução 5-fold, uso de `Pipeline` (zero *data leakage*) e determinismo (`random_state=42`).
- **Critério para liberar T3:** `ruff`, `pytest` e `python -m src.run_experiment` verdes com `results/metricas_cv.csv` gerado e os 3 cenários claros, PR/merge na `main`.

### 3ª Etapa — Task T3: Gráficos dos Resultados (Pessoa 3)
- **Pré-requisito:** `git pull origin main` contendo **T2** concluída e `results/metricas_cv.csv` real disponível.
- **O que fazer:**
  1. Em `src/plotting.py`, ler `results/metricas_cv.csv` e gerar apenas os 2 gráficos essenciais para o relatório em `results/`:
     - `results/curva_validacao_f1.png`: F1-Score de treino vs. validação (± desvio padrão) por `K`, destacando os valores exatos de **Overfitting**, **Boa Generalização** e **Underfitting**;
     - `results/metricas_cv_comparativo.png`: F1-Score, Precisão e Recall médios nos 5 folds para cada `K`.
  2. Ligar a chamada de geração de gráficos ao final de `src/run_experiment.py` (ou comando dedicado) e criar `tests/test_plotting.py` verificando a geração dos 2 PNGs.
- **Critério para liberar T4:** `ruff`, `pytest` verdes e os 2 gráficos gerados em `results/` revisados, PR/merge na `main`.

### 4ª Etapa — Task T4: Relatório (2–3 Páginas) & Roteiro de Vídeo (Pessoa 4)
- **Pré-requisito:** `git pull origin main` contendo **T1**, **T2** e **T3** concluídas com tabela e gráficos finais em `results/`.
- **O que fazer:**
  1. Atualizar `README.md` com instruções simples de instalação e execução do código.
  2. Escrever `docs/relatorio.md` e exportar `docs/relatorio.pdf` com **2 a 3 páginas**, contendo: escolha de modelo/hiperparâmetro/dataset, metodologia (5-fold CV + `StandardScaler` no `Pipeline`), tabela completa com médias de F1, Precisão e Recall, os 2 gráficos de `results/` e análise justificando os valores exatos de `K` para **Underfitting**, **Boa Generalização** e **Overfitting**.
  3. Escrever `docs/roteiro-video.md` enxuto mapeando o código real em `src/` e os resultados para orientar a gravação do vídeo.
- **Critério de conclusão do projeto:** `docs/relatorio.pdf` conferido (2–3 páginas), números 100% fiéis a `results/metricas_cv.csv` e roteiro alinhado ao código final, PR/merge na `main`.

---

## 3. Fluxo Git Sequencial da Equipe

1. Aprovar o **GATE_DOD** em [../loops/loop-01-experimento-ml/02-definicao-de-pronto.md](../loops/loop-01-experimento-ml/02-definicao-de-pronto.md).
2. **Pessoa 1** atualiza `main`, cria `feature/t1-setup-e-dados`, conclui T1, valida (`ruff` + `pytest`) e faz merge na `main`.
3. **Pessoa 2** faz `git pull origin main`, cria `feature/t2-experimento-cv`, conclui T2, valida e faz merge na `main`.
4. **Pessoa 3** faz `git pull origin main`, cria `feature/t3-graficos`, conclui T3, valida e faz merge na `main`.
5. **Pessoa 4** faz `git pull origin main`, cria `feature/t4-relatorio-e-video`, conclui T4, revisa a entrega final e faz merge na `main`.

---

## 4. Guia Rápido de Modelos Gemini por Etapa
- **Fechamento do `GATE_DOD` e análise crítica de resultados:** `Gemini 4 Hydrogen (High)`
- **Execução sequencial de `T1`, `T2`, `T3` e `T4`:** `Gemini 4 Neon` ou `Gemini 4 Carbon` (`Medium` / `High`)
- **Ajustes simples de formatação e lint:** `Gemini 4 Carbon` (`Low`)
