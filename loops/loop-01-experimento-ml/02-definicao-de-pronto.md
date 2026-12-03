# Definição de Pronto — loop-01-experimento-ml

> **Status:** `AGUARDANDO_APROVACAO_GATE_DOD`
> Execução: **sequencial e balanceada (`#1 T1 → #2 T2 → #3 T3 → #4 T4`)** · Escopo fechado a `Projetos para a 2a VA.md`.
> Limiar de aderência: **0,90** · Pesos: 1 (baixo), 2 (médio), 3 (alto) · Gate: `Sim` exige pontuação **1**.

## Critérios Funcionais (`DOD-xx`)

| ID | Tipo | Descrição verificável | Peso | Gate | Método | Rastreio | Issue |
|---|---|---|---|---|---|---|---|
| DOD-01 | Carga de dados | `src/data.py` carrega `load_breast_cancer` (`569 × 30`, sem `NaN`). | 2 | Sim | Teste automatizado | `FL-01` | `#1 (T1)` |
| DOD-02 | Validação de parâmetros | `src/config.py` valida `k_values` (7–10 valores únicos `>= 1`), `n_splits` e `random_state`, lançando `ValueError` em inválidos. | 2 | Sim | Teste automatizado | `CE-01..03`, `FL-02`, `CS-02` | `#1 (T1)` |
| DOD-03 | Pipeline anti-leakage | `src/experiment.py` constrói `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(...))])` sem ajuste prévio no dataset completo. | 3 | Sim | Teste + inspeção | `RN-01`, `RN-02` | `#2 (T2)` |
| DOD-04 | CV 5-fold e métricas | Executa `StratifiedKFold(5)` com `return_train_score=True`, calculando médias de F1-Score (+ std), Precisão e Recall nos 5 folds e F1 de treino. | 3 | Sim | Teste + execução | `RN-03`, `RN-04`, `FL-01` | `#2 (T2)` |
| DOD-05 | Evidência dos 3 cenários | `src/analysis.py` aponta explicitamente um `K` para **Overfitting**, **Boa Generalização** e **Underfitting** com base nas métricas obtidas. | 3 | Sim | Teste + execução | `RN-05`, `CS-01` | `#3 (T3)` |
| DOD-06 | Persistência e CLI | `python -m src.run_experiment` imprime a tabela no terminal e salva `results/metricas_cv.csv`. | 2 | Sim | Teste + CLI | `FL-01`, `CS-01` | `#3 (T3)` |
| DOD-07 | Gráficos essenciais | `src/plotting.py` gera `results/curva_validacao_f1.png` e `results/metricas_cv_comparativo.png` legíveis destacando os 3 cenários. | 2 | Sim | Teste + inspeção | `CS-01` | `#4 (T4)` |
| DOD-08 | Relatório, Vídeo e README | Cada issue contribui com sua seção em `docs/relatorio.md` e `docs/roteiro-video.md`; `#4 (T4)` atualiza `README.md` e exporta `docs/relatorio.pdf` (2–3 páginas). | 3 | Sim | Inspeção | `specs/02` | `#1–#4` |

## Padrões Técnicos Herdados (`PT-xx`)

| ID | Padrão | Peso | Gate | Método |
|---|---|---|---|---|
| PT-01 | Lint e formatação limpos (`ruff check src tests` e `ruff format --check src tests`) | 2 | Sim | Checker: `ruff` |
| PT-02 | 100% dos testes passando sem `skip` (`pytest -v`) | 3 | Sim | Checker: `pytest` |
| PT-03 | Rastreabilidade: todo `CE`/`RN`/`FL`/`CS` possui ≥ 1 teste que referencia o ID | 3 | Sim | Verifier: inspeção |
| PT-04 | Zero *data leakage* comprovado em código e teste | 3 | Sim | Verifier: inspeção + teste |
| PT-05 | Reprodutibilidade determinística (`random_state=42`, 2 execuções idênticas) | 2 | Sim | Checker: execução dupla |
| PT-06 | Execução real (smoke) ponta a ponta sem erros (`python -m src.run_experiment`) | 3 | Sim | Verifier: CLI |
| PT-07 | Sem segredos, `TODO`/`FIXME` pendentes ou código morto comentado | 1 | Não | Checker: inspeção |

---

## Perguntas de Aprovação para Fechar o `GATE_DOD`
1. **Faixa inicial de `K`:** aprovam os 9 valores `[1, 3, 5, 11, 21, 41, 81, 141, 221]`?
2. **Averaging do F1-Score:** preferem `f1_macro` (recomendado por equilibrar `malignant`/`benign`) ou `f1` binário?
