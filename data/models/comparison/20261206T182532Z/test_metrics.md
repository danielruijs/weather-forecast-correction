MAE on the test year (°C for temperature, mm/h for precipitation); RMSE score = mean over the 8 outputs of 1 − RMSE / raw MEPS RMSE.

| model | trained up to | Temperature +1 h | Temperature +6 h | Temperature +12 h | Temperature +24 h | Precipitation +1 h | Precipitation +6 h | Precipitation +12 h | Precipitation +24 h | RMSE score |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 2023-11-22 | 1.173 | 1.253 | 1.321 | 1.434 | 0.0700 | 0.0732 | 0.0765 | 0.0823 | 0.0000 |
| rolling_bias | 2023-11-22 | 1.121 | 1.205 | 1.277 | 1.400 | 0.1008 | 0.1051 | 0.1096 | 0.1179 | 0.0109 |
| xgboost | 2023-11-22 | 0.602 | 0.897 | 1.016 | 1.152 | 0.0662 | 0.0710 | 0.0742 | 0.0805 | 0.2245 |
| lstm | 2023-11-22 | 0.635 | 0.930 | 1.046 | 1.172 | 0.0678 | 0.0760 | 0.0772 | 0.0836 | 0.2447 |
| transformer | 2023-11-22 | 0.632 | 0.921 | 1.039 | 1.168 | 0.0705 | 0.0734 | 0.0758 | 0.0830 | 0.2451 |
| transformer (refit) | 2024-11-22 | 0.634 | 0.918 | 1.036 | 1.159 | 0.0688 | 0.0744 | 0.0738 | 0.0777 | 0.2470 |
