# Forecasting New Zealand Inflation

`00_gb_impl.ipynb`
- Forecast CPI YoY using from-scratch Gradient Boosting
- Benchmark vs persistence baseline via expanding window testing
- Loss functions: MSE, RMSE, MAE, Huber
- Weak learners: stumps, trees, Linear Regression, MLP, k-NN
- Gradient-based early stopping
- Tuning: tree depth, ensemble size, η + schedule, early stopping, lag count, data recency

`01_exo_feature.ipynb`
- Exogenous data: 16 datasets (RBNZ, StatsNZ, OECD)
- Feature engineering: GDP deflator, monthly → quarter mean resample, trend/seasonal decomposition, rolling mean, rolling sum, annual Δ, slope coefficients
- Feature selection: Xi-correlation add until val. MSE plateau, grouping exogenous, lag optimisation
- Tuning: η + data recency
- Q3 2024 forecast (CPI lags + timely exogenous)

`02_model_bench.ipynb`
- Benchmark custom GB vs XGBoost, LightGBM, CatBoost, sklearn GB (MSE, RMSE, MAE, MAPE) → custom GB beats unoptimised variants
- Plot predictions across models and identify hard quarters, analyse train vs validation errors
- Benchmark Linear, Ridge, Lasso, Decision Tree, Random Forest, Extra Trees, MLP, SVR, k-NN
- Tuning boosting algorithms + Random Forest + Extra Trees

`03_sagemaker_ts.ipynb`
- Import data to S3, process via SKLearnProcessor in SageMaker
- Autopilot time-series for next-quarter forecast + expanded window testing
- Test strongest base model (DeepAR+) + predict Q3 2024 → custom GB wins
- SageMaker XGBoost training, tuning (plot MSE/time and hyperparameter impact), inference

