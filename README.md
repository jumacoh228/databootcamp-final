# Corporate Credit Rating Prediction Using Machine Learning

**Azamat Alimdjanov** · Data Bootcamp, Fall 2026 · NYU Stern · Prof. Jacob Koehler

## Repository structure

```
data/corporate_rating.csv     the dataset (2,029 ratings, from Kaggle / OpenML)
src/prep.py                   shared code: loading, rating groups, outlier capping, metrics
notebooks/01_eda.ipynb        data understanding and exploratory analysis
notebooks/02_modeling.ipynb   preprocessing, 6 models + baseline, evaluation, feature importance
images/                       charts saved by the notebooks (used in the slides)
models/                       saved best model and the results table
app/app.py                    small Streamlit app that uses the saved model
presentation/                 slides
```

To reproduce: `pip install -r requirements.txt`, then run the two notebooks in order from the `notebooks/` folder. To try the app: `streamlit run app/app.py` from the repo root.

---

## 1. Introduction

A credit rating is a rating agency's opinion of how likely a company is to repay its debt. Ratings drive the interest rate a company pays on its bonds, and a lot of investors (pension funds, insurers, banks) can only hold *investment grade* bonds, meaning BBB or better. Getting a rating is slow and expensive, and only large companies have one.

The question for this project:

> **Can machine learning predict a company's credit rating from its financial ratios, and which ratios matter most?**

I followed the CRISP-DM steps: business understanding, data understanding (EDA notebook), data preparation, modeling and evaluation (modeling notebook), and a simple deployment (Streamlit app).

**Summary of findings**

- Predicting the *exact* rating group of a company the model has never seen is hard. The best model (random forest) gets 35% accuracy and a macro F1 of 0.31 across 6 rating groups, compared to 30% accuracy and 0.08 macro F1 for always guessing BBB.
- The model is usually close: 83% of its predictions are the right group or one group off, and it gets **investment grade vs. junk right 75% of the time** (vs. 57% for the naive guess).
- Simple models do about as well as complex ones. Logistic regression was nearly tied with the random forest, while XGBoost and the neural network did not do better.
- **Profitability and cash flow** (return on assets, return on capital, profit margins, operating cash flow per share) are the most important features. **Leverage** (debt ratio) matters mostly for identifying the lowest rated, distressed companies.
- Splitting train/test **by company** matters a lot. A random row split makes the same model look much better (47% accuracy) because the same companies appear in both sets.

## 2. Data description

**Source:** *Corporate Credit Rating* dataset by Alan Gewerc on Kaggle, also hosted on OpenML (dataset 43344). The ratings come from opendatasoft and the financial ratios from financialmodelingprep.

- 2,029 ratings of 593 large US companies (NYSE/Nasdaq)
- Agencies: S&P (744), Egan-Jones (603), Moody's (579), Fitch (100), DBRS (3)
- Dates: mostly 2012 to 2016 (a few older ones back to 2005)
- 25 financial ratios in five groups: liquidity (current, quick, cash ratio, days of sales outstanding), profitability (margins, ROA, ROE, ROCE, tax rate), debt (debt ratio, debt/equity, equity multiplier), operating performance (asset turnover, fixed asset turnover, payables turnover), and cash flow (cash flow per share, cash flow margins)
- Other columns: company name, ticker, agency, date, sector (12 sectors)
- Target: the rating, from AAA down to D (10 classes)

I checked these numbers against the downloaded file: 2,029 rows, 25 ratios, 10 rating classes, no missing values, no duplicate rows.

**Main issues found in the EDA** (`notebooks/01_eda.ipynb`):

1. **Imbalanced classes.** BBB is 33% of the data, while AAA has 7 rows, CC 5, C 2 and D 1. No model can learn a class from one example, so I merged the ratings into 6 ordered groups: **AA+** (AAA, AA), **A**, **BBB**, **BB**, **B**, **CCC-** (CCC, CC, C, D).
2. **Repeated companies.** 593 companies for 2,029 rows, about 3.4 ratings per company. If the same company is in training and test data, the model can just recognize it. So I split by company.
3. **Extreme outliers.** The medians look normal, but some values are clearly broken (asset turnover of 2.5 million, ROA of -40,000), mostly from tiny denominators. I cap each ratio at its 1st and 99th percentile, computed on the training data only.
4. **Redundant ratios.** Several ratios are almost the same thing (pretax margin vs. EBIT per revenue; debt/equity vs. equity multiplier, which is just D/E + 1).

The EDA also showed the expected patterns. Higher rated companies are more profitable (median ROA of 9.3% for AA+ vs 1.6% for B, and CCC companies lose money on average) and less leveraged (median debt ratio of 0.58 for AA+ vs 0.74 for B). But the distributions overlap a lot, and no single ratio has a rank correlation above about 0.45 with the rating.

![Rating distribution](images/rating_distribution.png)

![Profitability by rating](images/profitability_by_rating.png)

## 3. Models and methods

**Features:** the 25 ratios plus sector (one-hot), 37 columns in total. I dropped the company name, ticker and date (identifiers), and the rating agency (a new unrated company wouldn't have one). The rating itself and anything derived from it are excluded to avoid leakage.

**Split:** 80/20 train/test with `GroupShuffleSplit` grouped by ticker, so no company appears in both sets (1,610 training rows, 419 test rows). The class shares are similar in both sets.

**Preprocessing:** outlier capping with training-set percentiles; `StandardScaler` inside a pipeline for the models that need scaling (logistic regression, KNN, neural network), so it is also fit only on training folds.

**Model selection:** 5-fold `GroupKFold` cross-validation on the training set with a small grid search for each model. Scoring is **macro F1**, the average F1 over the 6 classes with each class weighted equally. I chose it because accuracy would reward a model that ignores the small classes.

**Class imbalance:** `class_weight="balanced"` for logistic regression, the decision tree and the random forest; balanced sample weights for XGBoost; a weighted cross-entropy loss for the neural network.

| Model | Library | Tuned settings | Why |
|---|---|---|---|
| Baseline | scikit-learn `DummyClassifier` | always predicts BBB | the bar to beat |
| Logistic Regression | scikit-learn | C | simple, interpretable |
| KNN | scikit-learn | k, weighting | "rate it like similar companies" |
| Decision Tree | scikit-learn | max depth, min leaf size | readable rules |
| Random Forest | scikit-learn | max depth, min leaf size (300 trees) | more stable than one tree |
| XGBoost | xgboost | max depth, learning rate (300 trees) | boosting, often strongest on tabular data |
| Neural Network | PyTorch | epochs (early stopping on a validation split) | nonlinear relationships |

The neural network is a small fully connected net: 37 inputs → 64 → 32 → 6 outputs with ReLU activations, cross-entropy loss and the Adam optimizer (learning rate 0.001). I picked the number of epochs (152) with a grouped validation set taken out of the training data, then retrained on the full training set.

**Metrics on the test set:** accuracy, macro precision and recall, macro F1, weighted F1, and *within-one-notch accuracy* (share of predictions that are the correct group or the next one up or down).

## 4. Results and interpretation

| Model | Accuracy | Macro F1 | Weighted F1 | Within one notch |
|---|---|---|---|---|
| **Random Forest** | **0.346** | **0.306** | 0.341 | **0.833** |
| Logistic Regression | 0.332 | 0.299 | 0.342 | 0.752 |
| Neural Network | 0.346 | 0.286 | 0.344 | 0.776 |
| Decision Tree | 0.289 | 0.267 | 0.299 | 0.699 |
| XGBoost | 0.341 | 0.261 | 0.337 | 0.833 |
| KNN | 0.317 | 0.250 | 0.309 | 0.783 |
| Baseline (always BBB) | 0.303 | 0.078 | 0.141 | 0.761 |

![Model comparison](images/model_comparison.png)

**How to read this:**

- All models beat the baseline by a lot on macro F1, so the ratios do contain information about credit quality.
- The **random forest** is best on macro F1. It was also best in cross-validation (0.31), so the result is not just a lucky test split.
- Exact accuracy is low for every model, around 33 to 35%. The ratings are fine-grained, the ratios are noisy, and the agencies also use information that isn't in the balance sheet (management, industry outlook, debt structure).
- Within-one-notch looks high, but the baseline already gets 76% on it, because A, BBB and BB (the three biggest groups) are all next to BBB. The random forest's 83% is a real improvement, but a smaller one than the raw number suggests.
- Logistic regression is almost as good as the random forest, and the "advanced" models (XGBoost, neural net) are not better. With about 1,600 training rows there isn't enough data for complex models to pay off.

**Where the model makes mistakes:** the confusion matrix shows most errors are one group off (A vs BBB, BBB vs BB). The weakest class is AA+, which is almost always predicted as A, because there are only about 70 training examples and AA and A companies look similar financially. The small CCC- class actually works better (F1 of 0.37), since distressed companies look clearly different: losses and high debt.

![Confusion matrix](images/confusion_matrix.png)

**Investment grade vs. junk:** if I collapse the predictions into investment grade (AA+, A, BBB) vs. high yield (BB, B, CCC-), the random forest is right 74.5% of the time, compared to 57% for always guessing investment grade.

**Leakage check:** with a plain random split of rows, the same random forest gets 47% accuracy and 0.43 macro F1, a lot higher than with the company split. The difference comes from the same company showing up in both training and test data. Results that use a random split overstate how well the model works on a new company.

**Which ratios matter:**

- *Permutation importance* for the random forest puts **return on assets** clearly first, followed by return on capital employed and return on equity, then sector (especially Public Utilities, which are almost all A/BBB).
- *SHAP* values for XGBoost rank **operating cash flow per share, debt ratio, gross profit margin and ROA** highest. The debt ratio is mostly important for the CCC- class.
- The first split of a decision tree is the pretax profit margin (around 2%), followed by the debt ratio for unprofitable companies and operating cash flow / ROA for profitable ones.

So the answer to the second part of the question: **profitability and cash generation are the main drivers of the predicted rating, and leverage mainly separates the distressed companies at the bottom.** This is in line with how agencies describe their own process.

![Permutation importance](images/permutation_importance.png)

![SHAP importance](images/shap_importance.png)

## 5. Conclusion and next steps

Financial ratios alone can give a rough estimate of a company's credit rating. They work well enough to separate investment grade from junk about 3 out of 4 times, and to land within one rating group most of the time. They are not good enough to replace an actual rating. The random forest was the best model, but a plain logistic regression was close, which suggests the relationship is fairly simple: more profitable and less indebted companies get better ratings.

**How it could be used (deployment):** a bank or investor could use a model like this as a first screen, for example to put a rough rating on private or unrated companies, or to flag rated companies whose financials look much worse than their rating. The `app/app.py` Streamlit app shows a simple version: enter the ratios and get a predicted rating group with probabilities.

**Limitations:**

- Small dataset (593 companies), with very few AAA/AA and CCC-or-lower companies.
- I couldn't verify that the financial data was available *before* each rating date. The ratios may come from statements released after the rating, which would make the results look better than they would in real use.
- Different agencies rate differently (Egan-Jones vs. S&P), and I left the agency out of the model.
- Only balance sheet ratios. No market data (stock price, volatility), company size, or qualitative information, which agencies definitely use.
- One train/test split. A different split would give somewhat different numbers.

**Next steps:**

1. Add company size (total assets or revenue) and market data like stock volatility, which are known to be strong predictors of credit risk.
2. Use the time dimension: predict *changes* in rating (upgrades/downgrades) from changes in ratios.
3. Try ordinal models that use the order of the ratings directly, instead of treating them as unrelated classes.
4. The FinBERT idea from class: add sentiment from earnings call transcripts or news around the rating date and see if text adds anything beyond the ratios.
5. Get a larger and more recent dataset (e.g. from Compustat through WRDS) to check whether the results hold.

## 6. References

- Gewerc, A. *Corporate Credit Rating* dataset. Kaggle: https://www.kaggle.com/datasets/agewerc/corporate-credit-rating (also OpenML dataset 43344: https://www.openml.org/d/43344)
- Golbayani, P., Florescu, I., & Chatterjee, R. (2020). A comparative study of forecasting corporate credit ratings using neural networks, support vector machines, and decision trees. *The North American Journal of Economics and Finance*, 54. https://arxiv.org/abs/2007.06617
- Koehler, J. Data Bootcamp, Fall 2026 course materials: https://github.com/jfkoehler/bootcamp_fa_26
- Libraries: pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost, PyTorch, SHAP, Streamlit
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). *NeurIPS*.
