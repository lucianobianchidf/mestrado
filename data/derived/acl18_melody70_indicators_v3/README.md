# ACL18 Melody70 — indicadores v3 (absoluto × relativo; SEM STR)

70 CSVs em `price/`, calculados por ação sobre o histórico completo.
Fonte: `data/acl18/price`, coluna `closing_price_for_label`.
Universo: `melody70_symbols.csv` (7 setores × 10 ações).

## Indicadores v2 preservados

- ret_vol20: desvio-padrão amostral (ddof=1) de 20 retornos logarítmicos; decimal, sem anualização.
- dist_sma20: P/SMA20 − 1; decimal.
- rsi14_centered: (RSI14 Wilder − 50)/50; intervalo [-1,+1]; seed de 14 variações.
- dist_ema20: P/EMA20 − 1; alpha=2/21, seed SMA20; decimal.

## Novos indicadores (6 × 2 = 12 colunas)

| Indicador | Coluna absoluta | Coluna relativa |
|---|---|---|
| MA20 | ma20_abs = SMA20(P) | ma20_rel = P/MA20−1 |
| STD20 | std20_abs = STD20(P), ddof=1 | std20_rel = STD20/P |
| LB20 | lb20_abs = MA20−2*STD20 | lb20_rel = P/LB20−1 |
| UB20 | ub20_abs = MA20+2*STD20 | ub20_rel = P/UB20−1 |
| EMA20 | ema20_abs = EMA20(P), alpha=2/21, seed SMA20 | ema20_rel = P/EMA20−1 |
| MACD(12,26) | macd_abs = EMA12−EMA26, seeds SMA | macd_rel = MACD/P |

*STR omitido por redundância com n_close.* As bandas seguem a convenção MA ± 2 STD, NÃO o texto matematicamente problemático impresso no artigo. As janelas 20/12/26 são escolhas explícitas desta reconstrução, não parâmetros atestados pelo artigo.

Os valores `_abs` são em unidades monetárias (ou MACD em unidades monetárias) e os `_rel` em escala decimal. Não há StandardScaler neste notebook; no treino, ajustar scaler apenas no conjunto de treinamento. Algumas colunas são duplicatas matemáticas intencionais: `ma20_rel = dist_sma20`, `ema20_rel = dist_ema20`.

A convenção `lb20_rel = P/LB20 - 1` exige LB20 > 0. Se a base contiver LB20 não positiva, a geração interrompe e indica a ação/datas; **não** há clipping, substituição oculta ou preenchimento de valores.

## Experimento 04: como selecionar as entradas

Entradas OHLC já transformadas pela base StockNet: `c_open`, `c_high`, `c_low`, `n_close`.

- **04A (absoluto)**: as 4 OHLC + `ma20_abs`, `std20_abs`, `lb20_abs`, `ub20_abs`, `ema20_abs`, `macd_abs`.
- **04B (relativo)**: as 4 OHLC + `ma20_rel`, `std20_rel`, `lb20_rel`, `ub20_rel`, `ema20_rel`, `macd_rel`.

Cada modelo recebe **10 features**, não 11, porque STR foi excluído. Não incluir as 4 features preservadas da v2 simultaneamente nessa comparação, especialmente `dist_sma20`/`dist_ema20`, pois duplicam entradas relativas.

Os indicadores de D usam apenas preços de D e anteriores; podem ser usados ao fechamento de D para prever D+1. A geração usa todo o histórico (para aquecimento e EMAs recursivas) antes de recortar 2014-01-02 até 2015-12-31. Os 19 primeiros registros são vazios para MA/STD/LB/UB/EMA, os 25 primeiros para MACD. A ret_vol20 tem 20 registros vazios. No intervalo de modelagem validado, nenhum indicador pode estar ausente.

A coluna `closing_price_for_label` não comprova por si só o tratamento de splits/dividendos. A base pode requerer auditoria específica de ajuste.

`validation_report.csv` documenta cobertura, ausência e aquecimento por ação; `manifest.json` registra fórmulas, grupos de entrada, hashes e commit de origem.
