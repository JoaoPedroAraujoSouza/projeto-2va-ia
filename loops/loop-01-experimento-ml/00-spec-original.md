# Spec Original — loop-01-experimento-ml

> Snapshot de entrada baseado em `Projetos para a 2a VA.md` e nas decisões do grupo (Modelo: KNN, Dataset: Breast Cancer Wisconsin).

- **Modelo escolhido:** `KNeighborsClassifier` (KNN)
- **Hiperparâmetro principal:** `n_neighbors` (`K`), variando de 7 a 10 valores distintos
- **Dataset escolhido:** Breast Cancer Wisconsin (`sklearn.datasets.load_breast_cancer`)
- **Avaliação:** validação cruzada 5-fold
- **Métricas:** F1-Score médio (principal), Precisão média e Recall médio
- **Cenários obrigatórios:** Underfitting, Boa Generalização e Overfitting
- **Divisão de equipe:** 4 pessoas (`T1`–`T4` conforme `docs/plano-equipe-tasks.md`)
