# Spec — Relatório Técnico (2–3 Páginas), Roteiro de Vídeo e README (Incremental T1–T4)

> Construção **incremental dentro de cada issue (`#1 T1 → #2 T2 → #3 T3 → #4 T4`)**: cada pessoa escreve a seção correspondente ao seu bloco em `docs/relatorio.md` e `docs/roteiro-video.md`. Na **#4 (`T4`)**, além dos gráficos e da Seção 4/Bloco 4, o responsável atualiza o `README.md` e exporta o `docs/relatorio.pdf` final (2 a 3 páginas).

## 1. Objetivo

Produzir os entregáveis documentais exigidos em [Projetos para a 2a VA.md](../Projetos%20para%20a%202a%20VA.md):
1. `README.md` atualizado com instruções de execução do código;
2. Relatório técnico curto (**2 a 3 páginas** em `docs/relatorio.md` + `docs/relatorio.pdf`);
3. Roteiro enxuto (`docs/roteiro-video.md`) para orientar a gravação do vídeo explicando o código e demonstrando domínio.

## 2. Entradas (`CE-xx`)

| ID | Artefato | Origem | Obrigatório | Regra |
|---|---|---|---|---|
| CE-01 | Código-fonte validado (`T1`–`T3`) | `src/*.py` | Sim | Deve estar na `main` com `ruff` e `pytest` verdes. |
| CE-02 | Resultados numéricos | `results/metricas_cv.csv` | Sim | 100% dos números do relatório devem bater com este arquivo. |
| CE-03 | Gráficos finais | `results/curva_validacao_f1.png` e `results/metricas_cv_comparativo.png` | Sim | Figuras geradas por `src/plotting.py`. |

## 3. Comportamento Esperado (`RN-xx` e `FL-xx`)

- **RN-01 (Extensão do relatório):** `docs/relatorio.pdf` deve ter estritamente **2 a 3 páginas**.
- **RN-02 (Conteúdo obrigatório do relatório):**
  1. Introdução e objetivo do experimento;
  2. Escolha do modelo (`KNeighborsClassifier`), hiperparâmetro (`n_neighbors`, faixa de 7–10 valores, demais parâmetros fixos) e dataset (`load_breast_cancer`);
  3. Metodologia (validação cruzada 5-fold estratificada, `StandardScaler` no `Pipeline`, métricas F1-Score principal + Precisão e Recall);
  4. Resultados: tabela completa com as médias nos 5 folds para cada `K` + os 2 gráficos de `results/`;
  5. Análise apontando **explicitamente o valor exato de `K`** para **Underfitting**, **Boa Generalização** e **Overfitting**, justificando o comportamento com base nas métricas obtidas;
  6. Conclusão breve.
- **RN-03 (Roteiro do vídeo):** `docs/roteiro-video.md` mapeando os arquivos reais em `src/` e os resultados finais para a gravação do vídeo.
- **FL-01 (Fidelidade de dados):** proibido citar valores divergentes de `results/metricas_cv.csv`.

## 4. Saídas (`CS-xx`)

- **CS-01:** `docs/relatorio.md` + `docs/relatorio.pdf` (2–3 páginas).
- **CS-02:** `docs/roteiro-video.md`.
- **CS-03:** `README.md` atualizado.
