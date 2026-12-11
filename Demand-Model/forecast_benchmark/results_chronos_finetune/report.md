# Fine-tuned Chronos-2 on the 2017 demand holdout

Fine-tune: LoRA, 600 steps, batch 8, learning rate 1e-05, seed 42, CPU only. Train 2014-06-01 to 2016-12-28 (942 days), test 2016-12-29 to 2017-12-19 (356 days). Temperature is a known future covariate, as in the best zero-shot variant. Settings run: h90 (horizon 90, context 512, 9.3 min), h356 (horizon 356, context 256, 10.1 min).

**Fine-tuning did not help.** It lowers the 2017 under-forecast but raises the error above the zero-shot model (MAE 32.10 and 32.66 against 28.16), as the section below shows.

## Scores

|                                  |    MAE |   RMSE |   MAPE_% |   sMAPE_% |   MASE |     R2 |   Bias |   coverage_80 |
|:---------------------------------|-------:|-------:|---------:|----------:|-------:|-------:|-------:|--------------:|
| Chronos-2+temp                   | 28.163 | 33.156 |    6.52  |     6.672 |  1.402 |  0.19  | 15.542 |        63.202 |
| SARIMAX+exog                     | 29.187 | 34.485 |    6.746 |     6.98  |  1.452 |  0.124 | 20.736 |       nan     |
| Ridge(+exog,lags)                | 29.538 | 35.364 |    6.844 |     7.02  |  1.47  |  0.078 | 16.353 |       nan     |
| LightGBM(+exog,lags)             | 29.835 | 35.615 |    6.962 |     7.12  |  1.485 |  0.065 | 14.97  |       nan     |
| Chronos-2+temp fine-tuned (h90)  | 32.099 | 36.978 |    7.674 |     7.64  |  1.597 | -0.008 |  4.965 |       nan     |
| Chronos-2                        | 32.486 | 39.555 |    7.425 |     7.718 |  1.617 | -0.153 | 21.916 |        59.27  |
| Chronos-2+temp fine-tuned (h356) | 32.662 | 36.879 |    7.838 |     7.807 |  1.625 | -0.002 |  5.417 |        38.202 |
| AutoARIMA                        | 35.156 | 44.476 |    7.951 |     8.342 |  1.75  | -0.458 | 24.824 |       nan     |
| WeeklyMean                       | 38.916 | 48.596 |    8.757 |     9.294 |  1.937 | -0.74  | 32.181 |       nan     |

Best model on this holdout: **Chronos-2+temp**.

## Does fine-tuning close the 2017 gap?

The gap is the under-forecast of 2017: every model trained on 2014-2016 comes out too low.

- Total bias over 356 days (actual minus forecast): 1768 units for Chronos-2+temp fine-tuned (h90), 5533 for zero-shot with temperature, 7382 for SARIMAX.
- MAE: 32.10 for the best fine-tune, 28.16 for zero-shot with temperature, 29.19 for SARIMAX.
- The bias changes sign in the year. The worst month for the best fine-tune is April 2017 at 48.6 units. In June to September the fine-tuned model over-forecasts, where the zero-shot model stays close.
- Neither setting reaches the zero-shot model: MAE 32.10 for the best fine-tune against 28.16 for zero-shot with temperature. The February to April under-forecast of 30 to 48 units is still there.
- The 80% interval holds the actual value on 63% of the days (Chronos-2+temp), 59% of the days (Chronos-2), 38% of the days (Chronos-2+temp fine-tuned (h356)), below the nominal 80%.

So the fine-tune lowers the annual under-forecast, but it does not make the forecast better: it replaces a steady low bias with a seasonal error, and the MAE rises. A model trained on the earlier years cannot learn the 2017 level, and it also learns the 2014-2016 seasonal shape, which the fine-tune then repeats too strongly.

## Charts

| File | Content |
| --- | --- |
| `ft_01_overlay.png` | actual vs both fine-tunes, zero-shot and SARIMAX on the 356 days |
| `ft_02_monthly_bias.png` | bias per month |
| `ft_03_metrics.png` | MAE and MAPE of every model |

## Files

| File | Content |
| --- | --- |
| `ft_compare.csv` | every model, year holdout |
| `ft_predictions_h90.csv`, `ft_predictions_h356.csv` | actual, fine-tuned forecast, 10% and 90% quantiles |
| `ft_monthly_bias.csv` | bias per month per model |
| `metrics.json` | settings and scores |

## Limits

- Fine-tuning sees 2014-2016 only. The 2017 level step comes from outside the series, so no training on the earlier years can learn it.
- Two settings, one random seed, no hyper-parameter search. The settings were fixed before the holdout was scored, and they are not tuned on the test window.
- CPU only: 119 M parameters, 600 LoRA steps. A GPU run could take many more steps.
- The 10% and 90% quantiles of the h90 setting were not saved, so its interval is not scored.

## Reproduce

```bash
cd Demand-Model/forecast_benchmark
.venv-chronos/bin/python run_chronos.py            # zero-shot, results_chronos/
.venv-chronos/bin/python run_chronos_finetune.py   # fine-tune + report, results_chronos_finetune/
```
