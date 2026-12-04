# Roteiro do Vídeo — Projeto 2 (2ª VA de IA)

> **Escopo:** apresentação objetiva do código em `src/`, demonstração de domínio metodológico (KNN + `n_neighbors` + Breast Cancer Wisconsin em 5-fold CV) e leitura dos resultados finais.
> **Estrutura em 4 blocos (sequencial `T1 → T2 → T3 → T4`):** Bloco 1 (Setup, Configuração e Dados) · Bloco 2 (Pipeline Anti-Leakage e CV 5-Fold) · Bloco 3 (Análise dos 3 Cenários, CSV e CLI) · Bloco 4 (Gráficos e Conclusão).

---

## Bloco 1 — Introdução, Configuração Validada e Carga do Dataset (`T1`)

- **Duração estimada:** ~1 min 15 s
- **Arquivos exibidos em tela:** `pyproject.toml`, `src/config.py`, `src/data.py`, `tests/test_data.py`

### Pontos de Fala
1. **Abertura e objetivo do projeto:**
   - Apresentar o escopo do Projeto 2: investigar o efeito do hiperparâmetro `n_neighbors` (`K`) no `KNeighborsClassifier` aplicado ao dataset Breast Cancer Wisconsin (`load_breast_cancer`), buscando identificar **Overfitting**, **Boa Generalização** e **Underfitting** via validação cruzada *5-fold*.
2. **Estrutura mínima do projeto (`pyproject.toml`):**
   - Mostrar rapidamente `pyproject.toml` destacando o ambiente enxuto apenas com as bibliotecas essenciais (`scikit-learn`, `pandas`, `matplotlib`, `pytest` e `ruff`) e as regras de lint/teste.
3. **Parâmetros travados e validação de contratos (`src/config.py`):**
   - Explicar `ExperimentConfig` e `DEFAULT_CONFIG`:
     - Grade de 9 valores ímpares de `K`: `(1, 3, 5, 11, 21, 41, 81, 141, 221)` — ímpares para evitar empates e cobrindo desde `K = 1` até `K = 221` (próximo da metade das `455` amostras de treino por *fold*);
     - Demais hiperparâmetros fixos (`weights="uniform"`, `metric="minkowski"`, `p=2`) para isolar o efeito exclusivo de `n_neighbors`;
     - `n_splits=5`, `random_state=42` e `averaging="macro"` (`f1_macro`, `precision_macro`, `recall_macro`) para equilibrar o peso entre as classes `malignant` (`212`) e `benign` (`357`).
   - Mostrar `validate_config` e `compute_min_train_fold_size`: garantir falha rápida com `ValueError` caso `k_values` saia da faixa de 7 a 10 valores únicos, tenha `K >= 455`, ou receba `n_splits`/`random_state` inválidos.
4. **Carga íntegra do dataset (`src/data.py`):**
   - Mostrar `load_dataset()` retornando `BreastCancerDataset(X, y, feature_names, target_names)` a partir de `load_breast_cancer(as_frame=True)`.
   - Destacar as checagens automáticas de integridade: formato `(569, 30)`, ausência de `NaN` ou valores infinitos, e presença das classes `malignant` (`0`) e `benign` (`1`).
5. **Confiabilidade garantida por testes (`tests/test_data.py`):**
   - Mostrar a suíte em `tests/test_data.py` validando dimensões do dataset e casos positivos/negativos da configuração, rodando `pytest -v` e `ruff check`.
   - **Gancho para o Bloco 2:** com os dados validados e a configuração congelada, o próximo bloco mostra como o `StandardScaler` é encapsulado dentro do `Pipeline` em cada *fold* para evitar *data leakage*.


---

## Bloco 2 — Pipeline Anti-Leakage e Validação Cruzada 5-Fold (`T2`)

- **Duração estimada:** ~1 min 15 s
- **Arquivos exibidos em tela:** `src/experiment.py`, `tests/test_experiment.py`

### Pontos de Fala
1. **Padronização sem *data leakage* (`build_knn_pipeline`):**
   - Mostrar `build_knn_pipeline(n_neighbors, config)` em `src/experiment.py` montando `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(...))])`.
   - Explicar por que `StandardScaler` é essencial no KNN (distância euclidiana é sensível à escala das 30 variáveis) e por que colocá-lo dentro do `Pipeline` garante que média e desvio padrão sejam calculados apenas nos 4 *folds* de treino a cada rodada.
   - Destacar que apenas `n_neighbors` varia, mantendo `weights="uniform"`, `metric="minkowski"` e `p=2` fixos conforme `src/config.py`.
2. **Motor de validação cruzada 5-fold (`run_cv_sweep`):**
   - Mostrar `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` preservando a proporção das classes (`37,3%` malignos e `62,7%` benignos) e garantindo reprodutibilidade entre todos os valores de `K`.
   - Explicar o uso de `cross_validate(..., scoring=validated.scoring, return_train_score=True)`: para cada um dos 9 valores de `K`, calcula as médias nos 5 *folds* de `f1_val_mean`, `f1_val_std`, `precision_val_mean`, `recall_val_mean` e `f1_train_mean`, retornando um DataFrame estruturado.
   - Ressaltar por que `f1_train_mean` é coletado junto à validação: comparar treino vs. validação é o que permite diagnosticar *overfitting* (`K` pequeno) e *underfitting* (`K` grande).
3. **Verificação automatizada (`tests/test_experiment.py`):**
   - Mostrar os testes comprovando que o `StandardScaler` recebe a média exata de cada *fold* de treino (e não a média global do dataset), além dos testes de determinismo (`random_state=42`) e validação das métricas.
   - **Gancho para o Bloco 3:** com a tabela de médias dos 5 *folds* calculada, o próximo bloco implementa a identificação automática dos 3 cenários, a exportação do CSV e a interface de linha de comando (`CLI`).


---

## Bloco 3 — Análise dos Três Cenários, Exportação CSV e CLI (`T3`)

- **Duração estimada:** ~1 min 15 s
- **Arquivos exibidos em tela:** `src/analysis.py`, `src/run_experiment.py`, `tests/test_analysis.py`, `results/metricas_cv.csv`

### Pontos de Fala
1. **Identificação objetiva dos 3 cenários pelas métricas (`src/analysis.py`):**
   - Mostrar `ScenarioSummary`, `identify_scenarios` e `annotate_scenarios`: em vez de fixar índices arbitrários, o código seleciona os três valores exatos de `K` diretamente a partir das curvas da validação cruzada:
     - **Boa Generalização (`K = 3`):** maximiza `f1_val_mean` (`0.9637 ± 0.0187`), atingindo também a maior Precisão (`0.9704`) e o maior Recall (`0.9590`), com *gap* reduzido para o treino (`0.9792`);
     - **Overfitting (`K = 1`):** na região de alta complexidade (`K < 3`), apresenta memorização total do treino (`f1_train_mean = 1.0000`) e recuo na validação (`0.9467`), gerando o maior *gap* positivo (`+0.0533`);
     - **Underfitting (`K = 221`):** na região de suavização excessiva (`K > 3`), sofre queda conjunta em treino (`0.8412`) e validação (`0.8383`), com forte perda de Recall (`0.8181`) devido ao domínio da classe majoritária (`benign`) na votação.
2. **Persistência segura e execução via linha de comando (`src/run_experiment.py`):**
   - Mostrar `save_metrics_csv` e `run_experiment`: validação *fail-fast* (`FL-02`) antes de rodar a validação cruzada ou criar pastas/arquivos, gravando `results/metricas_cv.csv` em UTF-8 sem valores ausentes.
   - Executar ao vivo no terminal `python -m src.run_experiment`, exibindo a tabela alinhada com os 9 valores de `K`, o resumo explícito dos 3 cenários e a confirmação do arquivo `results/metricas_cv.csv`.
3. **Testes unitários e de integração (`tests/test_analysis.py`):**
   - Destacar os testes cobrindo curvas sintéticas, desempates determinísticos, rejeição de entradas inválidas sem gerar arquivos parciais, determinismo no dataset real e execução do módulo via `subprocess`.
   - **Gancho para o Bloco 4:** com os resultados consolidados em `results/metricas_cv.csv`, o bloco final (`T4`) gera as duas visualizações gráficas em `results/`, atualiza o `README.md` e fecha a conclusão e o PDF do relatório.

