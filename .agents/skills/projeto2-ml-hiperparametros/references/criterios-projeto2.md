# Critérios do Projeto 2 — KNN (`n_neighbors`) + Breast Cancer

## 1. Requisitos Inegociáveis do Enunciado + Decisões do Grupo
1. **Modelo fixo:** `KNeighborsClassifier` (parâmetros secundários fixos: `weights="uniform"`, `metric="minkowski"`, `p=2`).
2. **Hiperparâmetro principal:** `n_neighbors` (`K`), variando **7 a 10 valores distintos** (preferencialmente ímpares para evitar empates na votação binária).
3. **Dataset fixo:** `load_breast_cancer` (`569` amostras, `30` atributos contínuos, 2 classes: maligno `0` e benigno `1`).
4. **Escala e Data Leakage:** `StandardScaler` obrigatório dentro de `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])` para que média e desvio padrão sejam ajustados **apenas nos 4 folds de treino** de cada split.
5. **Cenários obrigatórios (comportamento típico do KNN):**
   - **Overfitting (`K` pequeno, ex. `1`):** F1 de treino `1,000` (decora cada ponto/ruído do treino) com queda ou maior variância/gap frente à validação.
   - **Boa Generalização (`K` intermediário):** maior F1-Score médio em validação nos 5 folds com gap reduzido para o treino.
   - **Underfitting (`K` grande):** modelo suavizado em excesso; queda simultânea de F1 em treino e validação, aproximando-se do viés da classe majoritária.
6. **Avaliação:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
7. **Métricas:** **F1-Score médio** (principal) + **Precisão média** + **Recall médio** nos 5 folds (além dos scores de treino para diagnosticar overfitting vs. underfitting).
8. **Entregáveis:** código Python reproduzível, relatório curto (**2 a 3 páginas**) e vídeo gravado explicando o código.

## 2. Nota Metodológica: `f1` Binário vs. `f1_macro` no Breast Cancer
- No `load_breast_cancer`, a distribuição de classes é levemente desbalanceada (`212` malignos / `357` benignos; no Scikit-learn, `0 = malignant` e `1 = benign`).
- **`f1_macro`** calcula a média não ponderada do F1 das duas classes (`malignant` e `benign`), evitando que a classe majoritária (`benign`) domine a métrica e dando peso igual à detecção de tumores malignos — **recomendado como métrica principal**, ou acompanhar `f1` binário com `pos_label` explícito. A escolha final é travada no `GATE_DOD`.

## 3. Padrões Técnicos Herdados (`PT-xx` para DoD)

| ID | Padrão | Tipo | Peso | Verificação |
|---|---|---|---|---|
| PT-01 | Lint e formatação limpos (`ruff check` e `ruff format --check`) | Gate | 2 | Comando `ruff` |
| PT-02 | 100% dos testes passando sem `skip` (`pytest`) | Gate | 3 | Relatório `pytest` |
| PT-03 | Rastreabilidade: cada `CE`, `RN`, `FL` e `CS` possui ≥ 1 teste que o referencia | Gate | 3 | Inspeção / `pytest -v` |
| PT-04 | Sem *data leakage*: `StandardScaler` encapsulado no `Pipeline` dentro do CV | Gate | 3 | Inspeção de código + teste |
| PT-05 | Reprodutibilidade determinística: `random_state` fixo (2 execuções produzem métricas idênticas) | Gate | 2 | Execução dupla / teste |
| PT-06 | Execução real (smoke) ponta a ponta gera tabela e gráficos em `results/` | Gate | 3 | Execução CLI |
| PT-07 | Código limpo sem segredos, `TODO`/`FIXME` pendentes ou código morto comentado | Desejável | 1 | Inspeção / `ruff` |
| PT-08 | `README.md` de uso atualizado com comandos exatos para reproduzir resultados e testes | Desejável | 1 | Inspeção |
