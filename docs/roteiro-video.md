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
