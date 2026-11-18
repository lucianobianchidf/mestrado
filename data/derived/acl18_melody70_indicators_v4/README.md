# ACL18 Melody70 — dados v4: OHLC absoluto reconstruído

Fonte: `data/derived/acl18_melody70_indicators_v3/price` (70 arquivos), sem qualquer alteração da v3.
Universo: as mesmas 70 ações e os mesmos 7 setores (10 por setor).

A v4 **preserva todas as colunas da v3** e adiciona apenas quatro colunas, em unidades monetárias:

- `open_abs = closing_price_for_label*(1+c_open/100)`
- `high_abs = closing_price_for_label*(1+c_high/100)`
- `low_abs = closing_price_for_label*(1+c_low/100)`
- `close_abs = closing_price_for_label`

A convenção `c_*` é em pontos percentuais: 1.0 corresponde a 1%, não a 100%.
`open_abs`, `high_abs`, `low_abs`, `close_abs` representam **níveis de preço** (não `np.abs`).

## Experimento 06 — entrada de 10 dimensões

`open_abs`, `high_abs`, `low_abs`, `close_abs`, `ma20_abs`, `std20_abs`, `lb20_abs`, `ub20_abs`, `ema20_abs`, `macd_abs`.

O Experimento 05 utilizava, em vez disso, `c_open`, `c_high`, `c_low`, `n_close` + os mesmos 6 indicadores absolutos.
Todas as demais condições (datas, splits, arquitetura, cenários, sementes, StandardScaler de treino) devem continuar iguais.
O scaler **não** foi ajustado na geração. Ajustar novo `StandardScaler` somente no treinamento do Experimento 06.

## Limitações e validações

Reconstrução algébrica consistente com os c_* e com a coluna de fechamento da v3; não é confirmação independente de OHLC original de mercado.
Não foi necessário usar shift, precios futuros, séries externas ou recálculo dos indicadores técnicos.
Testes: inversão c_*, positividade, Low <= Open/Close <= High com tolerância de arredondamento,
alinhamento temporal, datas iguais nas 70 ações, ausência de novos NaNs, preservação exata das colunas originais,
releitura dos CSVs e SHA-256. Conferência visual prévia com AAPL.

`validation_report.csv` fornece resultados por ação e diferenças informativas entre n_close e o retorno do fechamento;
`manifest.json` registra origem, destino, fórmulas, hashes, parâmetros, datas e grupo de features.
