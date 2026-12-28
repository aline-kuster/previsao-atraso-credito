# Previsão de atraso no pagamento

Modelo que estima a chance de um cliente de cartão atrasar o próximo pagamento.

**Dados:** 29.965 clientes de Taiwan, 2005 ([UCI, Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)), depois de tirar 35 linhas repetidas. 22,1% atrasaram.

## Resultado no teste (5.993 clientes que o modelo nunca viu)

| Modelo | AUC | KS | Atrasos encontrados | Acerto entre os marcados |
|---|---|---|---|---|
| Regra simples (atraso no último mês) | 0,696 | 0,366 | 51% | 50% |
| Regressão logística | 0,767 | 0,414 | 58% | 48% |
| **Árvore de decisão** | **0,779** | **0,428** | **61%** | **47%** |

Os 20% de clientes com maior risco concentram 51% dos atrasos. Nessa faixa, 56% atrasaram; na de menor risco, 6%.

![Resultados](results/resultados.png)

## Como foi feito

1. Criei 8 variáveis a partir de 6 meses de histórico: atrasos, uso do limite e valor pago.
2. Deixei de fora sexo, idade, estado civil e escolaridade. O modelo olha só para o comportamento de pagamento.
3. Separei 60% para treino, 20% para validação e 20% para teste.
4. Escolhi as configurações por validação cruzada no treino e o ponto de corte na validação. O teste só mede o resultado final.

## Limites

- Os dados são de Taiwan em 2005. Não dá para usar direto no Brasil de hoje.
- A árvore ganha da regressão logística por pouco (0,005 a 0,021 de AUC, intervalo de 95%). Se a prioridade for explicar a decisão ao cliente, a logística é uma escolha razoável.
- Metade dos clientes marcados como risco pagaria em dia. O corte ideal depende do custo de cada erro.

## Rodar

```bash
pip install -r requirements.txt
python src/treinar.py
```

Projeto de estudo de Aline Breda Kuster, feito com apoio de IA (Claude).
