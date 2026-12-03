# Loops de Engenharia (`loops/`)

Rastreamento das frentes do Projeto 2 adaptado do método **Specs & Loops** para o Antigravity (sem dependência dos scripts PowerShell de `agy-dev-flow-template/referencias-vlab/ia-planning/`).

## Estrutura por Loop
```text
loops/
└── loop-01-experimento-ml/
    ├── 00-spec-original.md          # cópia imutável da spec de specs/
    ├── 01-spec-refinada.md          # contratos CE, RN, FL, CS e decisão final de modelo/dataset
    ├── 02-definicao-de-pronto.md    # DOD-xx + PT-xx aprovados e congelados no GATE_DOD
    ├── iteracao-01/
    │   ├── planejamento-iteracao-01.md
    │   ├── checagem-iteracao-01.md  # saída real de ruff, pytest e smoke
    │   ├── verificacao-iteracao-01.md # pontuação 0 / 0,5 / 1 e índice de aderência
    │   └── log-iteracao-01.md
    └── resultado-final.md           # resumo da entrega e evidências finais
```

## Regras Principais
1. **GATE_DOD antes de codar:** nenhuma implementação em `src/` começa antes de o revisor aprovar `01-spec-refinada.md` e `02-definicao-de-pronto.md`.
2. **Critério de Pronto:** `CHECK` verde (`ruff` + `pytest` + smoke) ∧ todos os gates com pontuação `1` ∧ índice de aderência $\ge 0,90$.
3. **Separação processo vs. produto:** `loops/` guarda o processo de decisão e evidências; o código fica em `src/` e `tests/`, as saídas experimentais em `results/` e o relatório/roteiro em `docs/`.
