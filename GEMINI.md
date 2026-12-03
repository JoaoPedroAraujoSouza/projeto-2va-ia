# Regras de Trabalho — Fluxo Revisor/Orquestrador (Projeto 2 · 2ª VA de IA)

> **Decisões travadas pelo grupo:** Modelo **`KNeighborsClassifier` (KNN)** · Hiperparâmetro principal **`n_neighbors` (`K`)** · Dataset **`load_breast_cancer` (Breast Cancer Wisconsin)** · Execução **estritamente sequencial (`T1 → T2 → T3 → T4`)** · **Escopo fechado** ao enunciado em `Projetos para a 2a VA.md`.

## 1. Papéis: Revisor/Orquestrador vs. Agente Executor
- **Usuário (e equipe de 4 pessoas):** atuam como **Revisores e Orquestradores**. Nunca pedir para o usuário escrever/implementar código manualmente nem responder questionários abertos (usar opções objetivas quando uma decisão for necessária).
- **Agente:** executa o ciclo completo **Planejar → Implementar → Revisar** com rigor técnico e científico, devolvendo cada etapa fechada de forma didática para decisão rápida do revisor.

## 2. Ciclo Obrigatório por Etapa
1. **Planejar:** antes de alterações não-triviais, apresentar o plano enxuto, alternativas consideradas, *trade-offs* e riscos:
   - **Rigor de ML (KNN + Breast Cancer):** uso obrigatório de `StandardScaler` dentro de `Pipeline` por fold (zero *data leakage*), `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, faixa de 7–10 valores de `K` cobrindo **Overfitting**, **Boa Generalização** e **Underfitting**, e médias nos 5 folds de **F1-Score** (principal), **Precisão** e **Recall**.
   - **Escopo fechado:** implementar e documentar **somente** o necessário para atender a `Projetos para a 2a VA.md` (sem features, gráficos ou métricas extras fora do pedido).
2. **Implementar:** aplicar mudanças limpas e verificadas em branch dedicada (`feature/t<N>-<slug>`), respeitando a ordem sequencial **T1 → T2 → T3 → T4** (cada task parte da `main` já com a anterior integrada). **Nunca** executar `git push`, `merge` em `main` ou alterações destrutivas sem aprovação explícita.
3. **Revisar e Entregar Didaticamente:** ao final de cada etapa, apresentar:
   - **O que foi feito** (arquivos, configs e comandos executados/testados — `ruff`, `pytest`, execuções do experimento);
   - **Por que esta escolha** (fundamento metodológico de ML/arquitetura e aderência ao escopo);
   - **Pontos de atenção para revisão crítica** (riscos, casos de borda, interpretações de métricas/curvas, o que conferir no `git diff`);
   - **Recomendação de modelo** para o próximo passo.

## 3. Fluxo de Specs, GATE_DOD, Tasks Sequenciais (4 Pessoas) e Loops
- A ordem obrigatória **T1 → T2 → T3 → T4** e os critérios de passagem ficam em `docs/plano-equipe-tasks.md`.
- As especificações de entrada vivem em `specs/` (`01-experimento-ml-spec.md`, `02-relatorio-e-video-spec.md`).
- Antes de implementar código em `src/`, aprovar `01-spec-refinada.md` e `02-definicao-de-pronto.md` (`DOD-xx` + `PT-xx`) no **GATE_DOD** em `loops/loop-01-experimento-ml/`.
- O código do produto vai para `src/` e `tests/`; os artefatos experimentais (`metricas_cv.csv` e os 2 gráficos PNG) vão para `results/`; os documentos e entregáveis finais vão para `docs/`.

## 4. Economia Inteligente de Cota (Sem Perder Qualidade)
- **Nunca** sacrificar profundidade de planejamento, leitura de código afetado ou revisão crítica para economizar tokens.
- Economizar cota consultando `.agents/skills/projeto2-ml-hiperparametros/SKILL.md`, `docs/plano-equipe-tasks.md` e `specs/` em vez de reler arquivos históricos.
- Ao iniciar ou encerrar cada etapa, recomendar explicitamente a melhor combinação entre **modelo + nível de raciocínio (`Low`, `Medium`, `High`, `XHigh`)** dos modelos **Gemini** disponíveis:
  - **`Gemini 4 Hydrogen (High / XHigh)`:** refinamento de Specs & DoD (`GATE_DOD`), análise crítica de *underfitting*/*overfitting* e revisão do relatório técnico.
  - **`Gemini 4 Neon` / `Gemini 4 Carbon` (`Medium` / `High`):** execução sequencial das tasks `T1` → `T2` → `T3` → `T4` (código Python, gráficos, `pytest` e relatório/roteiro).
  - **`Gemini 4 Carbon` / `Gemini 4 Neon` (`Low`):** formatação simples, ajustes triviais de templates e lint/style fixes.
