# Corporate Credit Rating Prediction Using Machine Learning

Azamat Alimdjanov · Data Bootcamp, Fall 2026 · NYU Stern · Prof. Jacob Koehler

## What's in this repository

- [eda_notebook1.ipynb](eda_notebook1.ipynb) — exploratory data analysis
- [modelling_notebook2.ipynb](modelling_notebook2.ipynb) — data preparation, models, evaluation and interpretation
- [credit_rating_slides.pdf](credit_rating_slides.pdf) — presentation
- [corporate_rating.csv](corporate_rating.csv) — dataset

The notebooks are designed to run independently in Google Colab and load the CSV from this repository. Open the notebooks in the order above to follow the analysis.

## 1. Introduction

A credit rating is a rating agency's assessment of a company's creditworthiness. Ratings influence borrowing costs and can affect whether a bond is eligible for certain investment portfolios. Investment-grade ratings generally start at BBB (or its equivalent). A model based on financial ratios could help credit analysts identify companies that warrant closer review, particularly where a formal rating is unavailable.

The research question is:

**Can machine learning predict a company's credit rating from its financial ratios, and which ratios matter most?**

I followed the CRISP-DM framework: business understanding, data understanding, data preparation, modeling, evaluation and consideration of potential deployment.

### Summary of findings

- Predicting one of six rating groups for companies not seen during training is difficult. Logistic regression achieves the highest test macro F1 (0.299), compared with 0.078 for the majority-class baseline.
- Random forest achieves the highest exact-group accuracy (35.1%) and within-one-group accuracy (85.2%). The corresponding baseline scores are 30.3% and 76.1%.
- XGBoost has the highest grouped cross-validation macro F1 among the grid-searched models (0.306), slightly ahead of random forest (0.300). The rankings differ across validation and test metrics, so there is no clear overall winner.
- Collapsing the logistic regression predictions into investment grade versus below investment grade gives 75.2% accuracy, compared with 57.3% for always predicting investment grade.
- Profitability, cash flow and leverage contain useful information about credit quality. Return on capital employed has the highest permutation importance for logistic regression.
- The same random forest evaluated with a random row split reaches 47.3% accuracy, compared with 35.1% with a company-level split. This illustrates how a conventional split may give overly optimistic results when companies occur more than once.

## 2. Data description

The dataset is the [Corporate Credit Rating dataset](https://www.kaggle.com/datasets/agewerc/corporate-credit-rating) by Alan Gewerc on Kaggle, also hosted on [OpenML (dataset 43344)](https://www.openml.org/d/43344). The ratings originate from OpenDataSoft and financial ratios from Financial Modeling Prep.

- 2,029 rating observations from 593 US-listed companies.
- Five rating agencies: S&P (744), Egan-Jones (603), Moody's (579), Fitch (100) and DBRS (3).
- Rating dates range from August 2005 to December 2016, mostly 2012–2016.
- 25 financial indicators, covering liquidity, profitability, leverage, operating efficiency, cash flow and valuation.
- Additional variables include company name, ticker, rating agency, date and sector (12 sectors).
- The original target contains 10 rating categories, from AAA to D.

The dataset has no missing values or exact duplicate rows. However, companies appear multiple times, which matters for model evaluation.

### Exploratory data analysis

The main findings from the [EDA notebook](eda_notebook1.ipynb) are:

**Class imbalance.** BBB accounts for approximately 33% of observations, while AAA, CC, C and D contain very few examples. I combined the original 10 ratings into six ordered groups.

| Rating group | Original ratings | Observations |
|---|---|---:|
| AA+ | AAA, AA | 96 |
| A | A | 398 |
| BBB | BBB | 671 |
| BB | BB | 490 |
| B | B | 302 |
| CCC− | CCC, CC, C, D | 72 |
| **Total** | | **2,029** |

AA+ and CCC− are shorthand names for aggregated groups in this project, not individual rating-agency notches. The first three groups are investment grade and the last three are below investment grade.

**Repeated companies.** There are approximately 3.4 ratings per company on average. Randomly splitting individual rows could place similar observations from one company in both training and test data. I therefore split the data by company.

**Extreme outliers.** Some financial ratios have unusually large values, likely reflecting data errors or very small denominators. For example, asset turnover exceeds 2.5 million in one observation, while the minimum ROA is below −40,000. To reduce their influence, I cap the ratios at the 1st and 99th percentiles estimated from the training set.

**Sector differences.** Utilities are concentrated in higher rating groups, while energy companies include more low-rated observations. This supports including sector as a feature.

**Correlation and redundant variables.** Several ratios contain overlapping information, such as pretax profit margin and EBIT per revenue. Profitability variables have the strongest rank correlations with the ordered rating target: ROCE (−0.443), ROA (−0.439) and pretax profit margin (−0.408). The negative sign reflects the coding of higher numbers as worse ratings. Debt ratio has a positive rank correlation of 0.221.

The median financial ratios show a clear relationship between profitability, leverage and credit quality:

| Rating group | Median ROA | Median net profit margin | Median debt ratio |
|---|---:|---:|---:|
| AA+ | 9.3% | 11.6% | 57.6% |
| A | 6.7% | 9.4% | 61.9% |
| BBB | 4.9% | 7.3% | 62.8% |
| BB | 3.3% | 4.6% | 63.7% |
| B | 1.6% | 1.8% | 73.7% |
| CCC− | −1.9% | −4.1% | 82.7% |

The distributions still overlap substantially. Companies in different rating groups can have similar financial ratios, making exact classification difficult.

![Credit rating distribution](rating_distribution.png)

![Profitability by rating](profitability_by_rating.png)

## 3. Models and methods

### Features and preprocessing

The model uses the 25 financial indicators and 12 one-hot sector indicators, giving 37 features. Company name, ticker, date, rating agency and the original or transformed target are excluded from the feature matrix.

I use an approximately 80/20 company-level train/test split with `GroupShuffleSplit` (random seed 42). The training set contains 1,610 observations and the test set contains 419. The notebook verifies that no company appears in both sets.

Outlier limits are calculated from the full training set and applied to the training and test data. Logistic regression and KNN use `StandardScaler` inside their model pipelines, so scaling is fitted within each cross-validation fold. The neural network uses scaling fitted on its relevant training subset. One limitation is that the outlier limits are not re-estimated within every cross-validation fold.

The traditional and ensemble models are tuned using five-fold `GroupKFold` cross-validation, with companies kept together. Macro F1 is the main tuning metric because it gives equal weight to each rating class.

Class imbalance is addressed through balanced class weights in logistic regression, decision tree and random forest, balanced observation weights in XGBoost, and weighted cross-entropy in the neural network.

### Models

| Model | Implementation | Settings / approach |
|---|---|---|
| Baseline | scikit-learn DummyClassifier | Predicts the most frequent training class (BBB) |
| Logistic regression | scikit-learn | Regularization parameter C = 1 |
| K-nearest neighbors | scikit-learn | 3 neighbors, distance weighting |
| Decision tree | scikit-learn | Maximum depth 12, minimum 5 samples per leaf |
| Random forest | scikit-learn | 300 trees, maximum depth 10, minimum 3 samples per leaf |
| XGBoost | XGBoost | 300 trees, maximum depth 6, learning rate 0.1 |
| Neural network | PyTorch | 37 → 64 → 32 → 6, ReLU, weighted cross-entropy |

The neural network uses an Adam optimizer with a learning rate of 0.001. A company-level validation split within the training set is used to select the number of epochs (152 in the saved run). The network is then retrained on the full training set.

### Evaluation metrics

I report accuracy, macro precision, macro recall, macro F1, weighted F1 and within-one-group accuracy. Within-one-group accuracy measures the proportion of predictions that are either correct or one adjacent rating group away. It is useful because the categories are ordered, although it can hide errors that cross the investment-grade boundary.

## 4. Results and interpretation

The table below reports the saved outputs of the modeling notebook, using the grouped test set of 419 observations.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Within one group |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.329 | 0.309 | 0.330 | **0.299** | 0.340 | 0.759 |
| Neural network | 0.346 | 0.286 | 0.311 | 0.286 | **0.344** | 0.776 |
| Random forest | **0.351** | **0.316** | 0.282 | 0.280 | 0.339 | **0.852** |
| XGBoost | 0.341 | 0.310 | 0.264 | 0.269 | 0.328 | 0.842 |
| Decision tree | 0.296 | 0.266 | 0.287 | 0.269 | 0.301 | 0.726 |
| KNN | 0.303 | 0.275 | 0.239 | 0.247 | 0.296 | 0.764 |
| Baseline (always BBB) | 0.303 | 0.051 | 0.167 | 0.078 | 0.141 | 0.761 |

### Which model works best?

Logistic regression has the highest test macro F1 (0.299), the primary metric of this study. Random forest performs best on exact accuracy (35.1%) and within-one-group accuracy (85.2%). The neural network has the highest weighted F1 (0.344).

Grouped cross-validation macro F1 for the grid-searched models is:

| Model | Best CV macro F1 |
|---|---:|
| XGBoost | 0.306 |
| Random forest | 0.300 |
| Logistic regression | 0.253 |
| Decision tree | 0.246 |
| KNN | 0.244 |

XGBoost is slightly ahead in grouped cross-validation, but logistic regression has the strongest macro F1 in the held-out test results. The difference in rankings shows that the findings are sensitive to the split and metric. The test ranking should be treated as descriptive, not as an independently validated choice of deployment model.

All six predictive models improve on the majority-class baseline in macro F1. Exact classification accuracy remains modest, however. The available financial indicators omit information that rating agencies consider, such as management quality, competitive position, debt maturity and industry outlook.

The random forest's 85.2% within-one-group accuracy is useful, but even the baseline reaches 76.1% because most ratings are A, BBB or BB. Logistic regression reaches 75.9% on this metric, slightly below the baseline. The comparison therefore depends on which types of errors matter most.

### Classification errors

The saved notebook selects logistic regression for its confusion matrix and classification report because it has the highest test macro F1.

| Rating group | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| AA+ | 0.18 | 0.43 | 0.26 | 23 |
| A | 0.32 | 0.41 | 0.36 | 90 |
| BBB | 0.45 | 0.27 | 0.34 | 127 |
| BB | 0.52 | 0.33 | 0.41 | 102 |
| B | 0.26 | 0.33 | 0.29 | 57 |
| CCC− | 0.11 | 0.20 | 0.14 | 20 |

The model performs best on BB by class-level F1. The weakest group is CCC−, which contains only 20 test observations. Its low recall (20%) is particularly concerning for a credit risk application: the model misses most observations belonging to the lowest rating group.

### Investment grade vs. below investment grade

I also convert the logistic regression predictions into a binary classification without retraining the model.

| Actual group | Predicted investment grade | Predicted below investment grade |
|---|---:|---:|
| Investment grade | 190 | 50 |
| Below investment grade | 54 | 125 |

The resulting accuracy is **75.2%** (315 of 419 observations), compared with **57.3%** for always predicting investment grade. The improvement is meaningful, but 54 of 179 below-investment-grade observations (30.2%) are incorrectly classified as investment grade. This would be a serious concern in a lending or screening application. The model should be used only as an exploratory decision-support tool, not a substitute for a formal credit assessment.

### Why does the split matter?

To investigate the effect of repeated companies, I evaluate the same random forest configuration using two splitting approaches.

| Splitting approach | Accuracy | Macro F1 |
|---|---:|---:|
| Random row split | 0.473 | 0.428 |
| Company-level split | 0.351 | 0.280 |

The random row split has much higher scores. A likely reason is that observations from similar or identical companies can occur on both sides of the split. Although the two splits also contain different test observations, this comparison illustrates why grouping by company is important when the intended task is scoring unfamiliar companies.

### Which financial ratios matter most?

I use permutation importance on the logistic regression model to measure the average reduction in test macro F1 when each feature is shuffled.

| Feature | Mean reduction in macro F1 |
|---|---:|
| Return on capital employed | 0.0658 |
| Current ratio | 0.0263 |
| Gross profit margin | 0.0254 |
| Debt ratio | 0.0236 |
| Fixed asset turnover | 0.0223 |
| Operating profit margin | 0.0214 |
| Return on assets | 0.0209 |
| Net profit margin | 0.0200 |
| Transportation sector indicator | 0.0189 |
| Asset turnover | 0.0153 |

Return on capital employed has the highest permutation importance in the saved logistic regression results. Profitability, liquidity, leverage and operational efficiency all contribute to the predictions. These are measures of predictive importance, not evidence of causal effects.

The modeling notebook also uses SHAP to examine XGBoost predictions by rating group and a shallow decision tree to illustrate understandable decision rules. Since these are different models, their feature-importance rankings need not match those of logistic regression. Correlated financial ratios can also make the importance of individual variables difficult to isolate.

Overall, the EDA and model analysis suggest that profitability and cash generation contain useful information about credit quality, although financial ratios alone cannot fully explain agency ratings.

## 5. Conclusion and next steps

The results show that financial ratios can provide useful information about corporate credit quality, but predicting exact rating groups remains challenging. Logistic regression has the highest test macro F1, while random forest achieves the highest accuracy and within-one-group accuracy. The simpler model is competitive with more complicated models, which is valuable when the dataset is relatively small.

A possible use case is preliminary screening or identifying companies for further credit analysis. However, the model is not reliable enough to replace rating agencies or a full credit assessment.

### Limitations

- The dataset is small, contains imbalanced classes and is concentrated in 2012–2016.
- I cannot verify that the financial inputs were available before each rating date, so look-ahead bias may remain.
- Agencies may assign different ratings to the same company, and agency identity is not used by the models.
- Some financially important variables are missing, including company size, market volatility, interest coverage, debt maturity and qualitative information.
- Different metrics and splits produce different model rankings, and I do not have an additional independent test set.
- Outlier thresholds were fitted on the outer training set rather than within every cross-validation fold.
- The data contains publicly listed US companies, so the model has not been validated for private companies, smaller borrowers or other markets.

### Next steps

1. Obtain a larger, more recent dataset through a source such as Compustat via WRDS.
2. Verify financial statement publication dates and use time-based validation to eliminate potential look-ahead bias.
3. Add company size, interest coverage and market-based risk indicators, including stock volatility.
4. Try ordinal classification and metrics such as mean absolute rating-group error or quadratic weighted kappa.
5. Train a separate binary investment-grade classifier and assess the trade-off between incorrectly approving weaker borrowers and rejecting stronger ones.
6. Use grouped repeated validation to examine the stability of results, with all learned preprocessing inside each training fold.
7. Extend the analysis to rating upgrades and downgrades using changes in financial ratios.
8. Apply the FinBERT approach discussed in class to earnings-call transcripts or news and test whether sentiment adds predictive value beyond the financial ratios.

## 6. References

- Gewerc, A. *Corporate Credit Rating* dataset. [Kaggle](https://www.kaggle.com/datasets/agewerc/corporate-credit-rating); [OpenML](https://www.openml.org/d/43344).
- Golbayani, P., Florescu, I., & Chatterjee, R. (2020). A comparative study of forecasting corporate credit ratings using neural networks, support vector machines, and decision trees. *The North American Journal of Economics and Finance*, 54. [Preprint](https://arxiv.org/abs/2007.06617).
- Koehler, J. *Data Bootcamp, Fall 2026 course materials*. [GitHub](https://github.com/jfkoehler/bootcamp_fa_26).
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
- Libraries: pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost, PyTorch and SHAP.
