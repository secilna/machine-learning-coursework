# Wind Power Prediction Across Seven Wind Farms

Predicting the hourly power output of seven wind farms from weather forecasts, when about half of the forecasts are missing.

Course project for MATH482 at Boğaziçi University (Kaggle in-class competition).

![Missing weather blocks](figures/missing_weather.png)

## Problem

- Weather is missing in whole 24-hour blocks: 50% of the training data and 53% of the test data.
- The farms are related but not alike. Three share almost the same forecast, while two behave very differently from the rest.
- The test period comes after the training period, so a random split would give misleading scores.

## Approach

1. **Chronological validation.** Four expanding time windows, always predicting the future from the past.
2. **Filling in missing weather.** A small network per farm estimates its missing forecast from the other farms.
3. **Spatial neural network.** The model sees all seven farms at once, knows which forecasts are real, and has a separate output for each farm.
4. **Blending.** The final prediction is 60% spatial network and 40% simpler cross-farm network.

![Farm correlation and power curves](figures/farm_correlation_and_power_curve.png)

## Results

Average RMSE over the four time windows (lower is better):

| Model | RMSE |
|---|---|
| Constant prediction | 0.3015 |
| Cross-farm average + MLP, 3 seeds | 0.1761 |
| Spatial network, 3 seeds | 0.1734 |
| Spatial network, 5 seeds (Exp03) | 0.1718 |
| **Blend, weights chosen on earlier windows only** | **0.1687** |

The selected Kaggle submission scored **0.18592 public RMSE** and **0.17151 private RMSE**.

- Seeing all farms helps only when missing weather is filled in first. Without that step, the spatial network was worse than the simple model.
- The 3-seed spatial network's gain over the simple model is small: the 95% confidence interval still includes zero.
- Errors are clearly higher when a farm's own forecast is missing (0.200 against 0.148).

The modeling notebook also explores predicting the uncertainty of each forecast.

## Files

| File | Contents |
|---|---|
| [wind_power_modeling.ipynb](wind_power_modeling.ipynb) | Data exploration, validation, spatial network, uncertainty estimation |
| [exp04_blend.ipynb](exp04_blend.ipynb) | Blend weight selection and rebuilding the selected submission |
| `cv_utils.py`, `wp_lib.py` | Shared helper code, as used in the modeling notebook |

## Run it

The competition data is not included. Put `train.csv`, `test.csv` and `sample_submission.csv` next to the notebooks.

```bash
pip install -r requirements.txt
jupyter notebook wind_power_modeling.ipynb
```

- The saved runs used Python 3.12 on an Apple Silicon Mac.
- `exp04_blend.ipynb` also needs saved predictions from earlier experiments, which are not included. In the saved run it rebuilt the selected submission exactly.
- The final check in the modeling notebook compares a rerun of the uncertainty model with its earlier submission. The two were close but not identical.
