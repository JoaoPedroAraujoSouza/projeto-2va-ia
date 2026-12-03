# Projeto 2 (2ª VA de IA) — Investigação de Hiperparâmetro em ML (`KNN`)

Investigação empírica do impacto de **`n_neighbors` (`K`)** no desempenho e na generalização do modelo **`KNeighborsClassifier` (KNN)** aplicado ao dataset **Breast Cancer Wisconsin** (`load_breast_cancer`), avaliado via **validação cruzada 5-fold**.

> **Status atual:** Dev Flow, especificações de escopo fechado e plano sequencial para 4 pessoas (`T1 → T2 → T3 → T4`) alinhados e prontos para o **GATE_DOD**.

## Mapa do Repositório

| Caminho | Finalidade |
|---|---|
| [Projetos para a 2a VA.md](./Projetos%20para%20a%202a%20VA.md) | Enunciado oficial do Projeto 2 |
| [GEMINI.md](./GEMINI.md) | Regras de trabalho no Antigravity (Revisor/Orquestrador + fluxo sequencial) |
| [.agents/skills/projeto2-ml-hiperparametros/SKILL.md](./.agents/skills/projeto2-ml-hiperparametros/SKILL.md) | Skill condensada com critérios de ML, testes, métricas e entrega |
| [docs/plano-equipe-tasks.md](./docs/plano-equipe-tasks.md) | Separação sequencial de tasks para 4 pessoas (`T1 → T2 → T3 → T4`) e fluxo Git |
| [specs/01-experimento-ml-spec.md](./specs/01-experimento-ml-spec.md) | Especificação do pipeline experimental (`T1 → T2 → T3`) |
| [specs/02-relatorio-e-video-spec.md](./specs/02-relatorio-e-video-spec.md) | Especificação do relatório (2–3 páginas) e roteiro de vídeo (`T4`) |
| [loops/loop-01-experimento-ml/](./loops/loop-01-experimento-ml/02-definicao-de-pronto.md) | Spec refinada e Definição de Pronto aguardando aprovação no `GATE_DOD` |

## Decisões Fechadas pelo Grupo
1. **Modelo:** `KNeighborsClassifier` (`weights="uniform"`, `metric="minkowski"`, `p=2`)
2. **Hiperparâmetro principal:** `n_neighbors` (`K`, 7 a 10 valores distintos)
3. **Dataset:** Breast Cancer Wisconsin (`sklearn.datasets.load_breast_cancer`)
4. **Avaliação e Métricas:** **5-fold CV estratificada** (`StandardScaler` em `Pipeline`), reportando **F1-Score médio** (principal), **Precisão média** e **Recall médio**, e apontando os valores exatos de `K` para **Underfitting**, **Boa Generalização** e **Overfitting**.

## Ordem de Execução (Sequencial)
1. Aprovar o **GATE_DOD** em [loops/loop-01-experimento-ml/02-definicao-de-pronto.md](./loops/loop-01-experimento-ml/02-definicao-de-pronto.md).
2. **T1 (Pessoa 1)** → merge na `main` → **T2 (Pessoa 2)** → merge na `main` → **T3 (Pessoa 3)** → merge na `main` → **T4 (Pessoa 4)**.
