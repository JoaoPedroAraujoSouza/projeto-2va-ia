# Definição de Pronto — <loop-id>

> Contrato da frente atual. Aprovado no `GATE_DOD` antes da implementação.
> Limiar de aderência: **0,90** · Pesos: 1 (baixo), 2 (médio), 3 (alto) · Gate: `Sim` exige pontuação **1**.
> Pronto ⇔ `CHECK` verde ∧ todos os gates = `1` ∧ índice ≥ `0,90`.

## Critérios Funcionais (`DOD-xx`)

| ID | Tipo | Descrição verificável | Peso | Gate | Método | Rastreio |
|---|---|---|---|---|---|---|
| DOD-01 | `<tipo>` | `<critério objetivo e testável>` | 3 | Sim | Teste automatizado | `CE-01`, `RN-01` |

## Padrões Técnicos Herdados (`PT-xx`)

| ID | Padrão | Peso | Gate | Método | Ajuste neste loop |
|---|---|---|---|---|---|---|
| PT-01 | Lint e formatação limpos (`ruff check` e `ruff format --check`) | 2 | Sim | Checker: `ruff` | — |
| PT-02 | 100% dos testes passando sem `skip` (`pytest`) | 3 | Sim | Checker: `pytest` | — |
| PT-03 | Rastreabilidade: todo `CE`/`RN`/`FL`/`CS` tem ≥ 1 teste referenciando o ID | 3 | Sim | Verifier: inspeção | — |
| PT-04 | Sem *data leakage*: transformadores dentro de `Pipeline` no CV | 3 | Sim | Verifier: inspeção + teste | — |
| PT-05 | Reprodutibilidade determinística com `random_state` fixo | 2 | Sim | Checker: execução dupla | — |
| PT-06 | Execução real (smoke) gera tabela e gráficos em `results/` | 3 | Sim | Verifier: CLI | — |
| PT-07 | Sem segredos, `TODO`/`FIXME` pendentes ou código comentado morto | 1 | Não | Checker: inspeção | — |
| PT-08 | `README.md` atualizado com instruções de ambiente e reprodução | 1 | Não | Verifier: inspeção | — |

## Fora de Escopo

- `<listar explicitamente o que fica para outra spec/loop>`
