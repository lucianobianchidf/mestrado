# ACL18 Melody70 — indicadores v2

70 CSVs em `price/`, com histórico completo e todas as colunas originais preservadas.
Fonte: `data/acl18/price`, coluna `closing_price_for_label`.
Universo: `melody70_symbols.csv` (7 setores, 10 ações por setor).

## Features adicionadas

- ret_vol20: desvio-padrão amostral (ddof=1) de 20 retornos logarítmicos; decimal, sem anualização.
- dist_sma20: preço/SMA20 − 1; decimal.
- rsi14_centered: (RSI14 Wilder − 50)/50; entre −1 e +1; seed aritmética de 14 variações. Médias de ganhos/perdas ambas zero: RSI=50.
- dist_ema20: preço/EMA20 − 1; alpha=2/21, seed SMA dos primeiros 20 preços; decimal.

Cálculos por ação, usando o histórico até D inclusive, para uso após o fechamento de D.
EMA e RSI têm memória recursiva e são calculados antes do recorte temporal.
Os primeiros 20/19/14/19 registros, respectivamente, ficam vazios por aquecimento.
Não há preenchimento futuro, anualização, padronização ou alteração dos labels.
O período 2014-01-02 (inclusivo) a 2016-01-01 (exclusivo) foi validado sem indicadores ausentes.
O nome da coluna de preço não certifica sua metodologia de ajuste por eventos corporativos.

`validation_report.csv` detalha cobertura por ação. `manifest.json` registra fórmulas, hashes e commit de origem.
As colunas auxiliares dos gráficos não são exportadas. SMA e EMA são candidatas alternativas para ablação.
No modelo, selecione explicitamente as features e ajuste eventual scaler somente no treino.

Referências das recorrências: https://ta-lib.org/functions/rsi.html e https://ta-lib.org/functions/ema.html
