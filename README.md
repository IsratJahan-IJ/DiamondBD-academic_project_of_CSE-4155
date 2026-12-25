# DiamondBD-academic_project_of_CSE-4155
A diamond price prediction ML model 

Predicts the international price of a diamond from its carat, cut, color and clarity using a Random Forest model, then checks how much markup a shop in Bangladesh is charging.

## Dataset

The [diamonds dataset](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv) from seaborn: 53,940 rows and 10 columns. The notebook loads it from the URL, so no download is needed. Prices are in USD and are not Bangladeshi market data.

## Workflow

1. Load the data.
2. Explore it: carat distribution, price by cut, correlation heatmap, carat vs price.
3. Clean it: remove rows with zero dimensions and duplicates (53,775 rows remain).
4. Encode cut, color and clarity as ordered numbers.
5. Split into 80% training and 20% testing.
6. Train a `RandomForestRegressor` with 100 trees.
7. Evaluate, then plot residuals and actual vs predicted prices.
8. Verify a shop's price.

## Results (test set)

| Metric | Value |
|---|---|
| R² | 0.98 |
| Mean absolute error | $296.34 |
| Root mean squared error | $576.02 |
| Mean absolute percentage error | 8.24% |

## Price check example

**Input**

```python
verify_diamond_price(carat=1.0, cut='Ideal', color='G', clarity='VS1',
                     shop_price_bdt=1100000, gold_cost_bdt=20000,
                     exchange_rate=120)
```

**Output**

| Item | Value |
|---|---|
| Predicted price | $6,703.51 |
| Converted price | 804,421.52 BDT |
| Estimated fair price (with gold) | 1,226,632.28 BDT |
| Shop markup | 34.3% |
| Verdict | Fair/Standard |

| Markup | Verdict |
|---|---|
| Below 20% | Excellent |
| 20% to 60% | Fair/Standard |
| Above 60% to 100% | High |
| Above 100% | Fraud alert |

## How to run

Open `DiamondBD.ipynb` in Google Colab and choose **Runtime → Run all**. To run it locally:

```bash
pip install -r requirements.txt
jupyter notebook DiamondBD.ipynb
```

## Limitations

- The 50% fair markup and the verdict ranges are assumptions of this project.
- The exchange rate is entered by hand.
- The outlier-removed data (`df_final`) is calculated but not used to train the model.
- `cut='Very Good'` currently returns a spelling error in `verify_diamond_price`.
