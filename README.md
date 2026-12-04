# Projeto 2 (2ª VA de IA) — Investigação de Hiperparâmetro no KNN

Investigação empírica do efeito de **`n_neighbors` (`K`)** no classificador **`KNeighborsClassifier`** aplicado ao dataset **Breast Cancer Wisconsin** (`sklearn.datasets.load_breast_cancer`), avaliado via **validação cruzada estratificada 5-fold** com `StandardScaler` encapsulado em `Pipeline`.

## Estrutura do Projeto

- `src/config.py` — parâmetros fixos (`K_VALUES`, `N_SPLITS=5`, `RANDOM_STATE=42`, `KNN_PARAMS`, `SCORING`) e validação da grade de `K`.
- `src/data.py` — carga do dataset Breast Cancer Wisconsin (`569 × 30`).
- `src/experiment.py` — `Pipeline(StandardScaler + KNeighborsClassifier)` sem *data leakage* e execução da validação cruzada 5-fold (`cross_validate`).
- `src/analysis.py` — identificação dos três cenários (**Overfitting**, **Boa Generalização** e **Underfitting**) e exportação de `results/metricas_cv.csv`.
- `src/plotting.py` — geração dos gráficos `results/curva_validacao_f1.png` e `results/metricas_cv_comparativo.png`.
- `src/run_experiment.py` — ponto de entrada que executa todo o fluxo e imprime a tabela consolidada.
- `tests/test_pipeline.py` — testes essenciais (integridade do dataset, prova anti-*data leakage*, determinismo, CSV e gráficos).
- `results/` — tabela `metricas_cv.csv` e gráficos PNG gerados pelo experimento.
- `docs/relatorio.md` e `docs/relatorio.pdf` — relatório técnico curto (3 páginas).

## Instalação

Com `uv` (recomendado — igual em Linux/macOS e Windows):

```bash
uv sync --frozen --extra dev
```

Ou com `pip` em um ambiente virtual Python 3.12+:

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Execução e Verificação

Executar o experimento completo (imprime a tabela no terminal, exporta `results/metricas_cv.csv` e gera os 2 gráficos PNG em `results/`):

**Linux / macOS:**

```bash
.venv/bin/python -m src.run_experiment
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m src.run_experiment
```

Rodar testes e lint/formatação:

**Linux / macOS:**

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\ruff.exe format --check src tests
```

> **Dica no Windows:** se o `pytest` retornar `PermissionError` ao acessar a pasta `Temp`, execute com `--basetemp=.pytest_cache\tmp`.

## Gráficos

O módulo `src/plotting.py` usa o backend `Agg` do Matplotlib para salvar os gráficos diretamente em arquivo (sem abrir janela interativa) ao rodar `src.run_experiment`:

- `results/curva_validacao_f1.png` — curva de validação (F1 Treino vs. Validação ± desvio padrão).
- `results/metricas_cv_comparativo.png` — comparativo de F1-Score, Precisão e Recall por `K`.

Para abrir as imagens pelo terminal:

**Linux / macOS:**

```bash
xdg-open results/curva_validacao_f1.png          # no macOS: open ...
xdg-open results/metricas_cv_comparativo.png     # no macOS: open ...
```

**Windows (PowerShell):**

```powershell
start results\curva_validacao_f1.png
start results\metricas_cv_comparativo.png
```

Para regerar apenas os gráficos a partir de `results/metricas_cv.csv` (sem re-executar a validação cruzada):

```bash
# Linux / macOS
.venv/bin/python -c "import pandas as pd; from src.plotting import generate_plots; print(generate_plots(pd.read_csv('results/metricas_cv.csv')))"

# Windows (PowerShell)
.\.venv\Scripts\python.exe -c "import pandas as pd; from src.plotting import generate_plots; print(generate_plots(pd.read_csv('results/metricas_cv.csv')))"
```

## Resumo dos Resultados (5-Fold Stratified CV · `f1_macro`)

| Cenário | `K` (`n_neighbors`) | F1 Validação | Precisão Validação | Recall Validação | F1 Treino |
|---|---:|---:|---:|---:|---:|
| **Overfitting** | `1` | `0.9467 ± 0.0225` | `0.9527` | `0.9427` | `1.0000` |
| **Boa Generalização** | `3` | `0.9637 ± 0.0187` | `0.9704` | `0.9590` | `0.9792` |
| **Underfitting** | `221` | `0.8383 ± 0.0355` | `0.9049` | `0.8181` | `0.8412` |
