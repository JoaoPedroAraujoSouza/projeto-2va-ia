# Spec — <Nome da frente / experimento>

## 1. Objetivo

<Qual problema/etapa do Projeto 2 resolve e qual entregável produz.>

## 2. Configuração Experimental (preencher ou marcar para o GATE_DOD)

- **Modelo (`sklearn`):** `<ex.: MLPClassifier / DecisionTreeClassifier / KNeighborsClassifier / RandomForestClassifier>`
- **Hiperparâmetro principal:** `<ex.: alpha / max_depth / n_neighbors / hidden_layer_sizes>`
- **Faixa de valores (7 a 10 valores):** `<lista exata com 7 a 10 valores>`
- **Hiperparâmetros fixos:** `<ex.: random_state=42, max_iter=1500, early_stopping=False>`
- **Dataset:** `<ex.: load_digits / load_breast_cancer / load_wine / make_moons>`
- **Esquema de CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Averaging das métricas:** `<f1 / f1_macro + precision + recall>`

## 3. Entradas (`CE-xx`)

| ID | Campo / Artefato | Tipo / Origem | Obrigatório | Regras conhecidas |
|---|---|---|---|---|
| CE-01 | `<campo>` | `<tipo>` | `<Sim/Não>` | `<regra de validação>` |

## 4. Comportamento Esperado e Regras (`RN-xx` / `FL-xx`)

- `RN-01`: <regra de negócio / rigor metodológico>
- `FL-01`: <fluxo lógico principal ou de erro>

## 5. Saídas (`CS-xx`)

- **Sucesso (`CS-01`):** `<arquivos, tabelas, gráficos ou documentos gerados>`
- **Erro (`CS-02`):** `<validação explícita / falha controlada quando entrada for inválida>`

## 6. Restrições e Comandos Técnicos

- **Stack:** Python 3.12+, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `pytest`, `ruff`
- **Local do código:** `src/`, `tests/`, `results/`, `docs/`

| Etapa | Comando |
|---|---|
| Lint | `ruff check src tests` |
| Format | `ruff format --check src tests` |
| Testes | `pytest -v` |
| Cobertura | `pytest --cov=src --cov-branch --cov-report=term-missing` |
| Smoke | `python -m src.run_experiment` |
