MAE on the test year (°C for temperature, mm/h for precipitation). Wet hours: observed or raw MEPS precipitation above 0.1 mm/h (the same hours for every model; most hours are dry, where MEPS's 0 is hard to beat). RMSE score = mean over the 8 outputs of 1 − RMSE / raw MEPS RMSE. – = no value (e.g. no wet hours).

| model | trained up to | Temperature +1 h | Temperature +6 h | Temperature +12 h | Temperature +24 h | Precipitation +1 h | Precipitation +6 h | Precipitation +12 h | Precipitation +24 h | Precipitation, wet hours +1 h | Precipitation, wet hours +6 h | Precipitation, wet hours +12 h | Precipitation, wet hours +24 h | RMSE score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 2023-11-22 | 1.173 | 1.253 | 1.321 | 1.434 | 0.0700 | 0.0732 | 0.0765 | 0.0823 | 0.491 | 0.508 | 0.526 | 0.561 | 0.0000 |
| rolling_bias | 2023-11-22 | 1.121 | 1.205 | 1.277 | 1.400 | 0.1008 | 0.1051 | 0.1096 | 0.1179 | 0.488 | 0.505 | 0.523 | 0.559 | 0.0109 |
| last_error | 2023-11-22 | 0.745 | 1.279 | 1.493 | 1.524 | 0.0700 | 0.0732 | 0.0765 | 0.0823 | 0.491 | 0.508 | 0.526 | 0.561 | 0.0249 |
| xgboost | 2023-11-22 | 0.602 | 0.897 | 1.016 | 1.152 | 0.0662 | 0.0710 | 0.0742 | 0.0805 | 0.391 | 0.409 | 0.419 | 0.437 | 0.2245 |
| lstm | 2023-11-22 | 0.635 | 0.930 | 1.046 | 1.172 | 0.0678 | 0.0760 | 0.0772 | 0.0836 | 0.373 | 0.393 | 0.402 | 0.422 | 0.2447 |
| transformer | 2023-11-22 | 0.632 | 0.921 | 1.039 | 1.168 | 0.0705 | 0.0734 | 0.0758 | 0.0830 | 0.391 | 0.405 | 0.414 | 0.431 | 0.2451 |
| transformer (refit, published) | 2024-11-22 | 0.634 | 0.918 | 1.036 | 1.159 | 0.0688 | 0.0744 | 0.0738 | 0.0777 | 0.375 | 0.405 | 0.404 | 0.412 | 0.2470 |
