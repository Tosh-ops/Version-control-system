# Supply Chain ML Model Comparison (DataCo)

Comparison of 9 classifiers, 7 regressors and PyTorch neural networks on the DataCo Smart Supply Chain dataset (Mendeley, CC BY 4.0). Targets: late delivery and fraud (classification), sales per customer and order item quantity (regression).

## How to run
1. `git clone https://github.com/Tosh-ops/Version-control-system`
2. `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt statsmodels`
3. Download the dataset from https://data.mendeley.com/datasets/8gx2fvg2k6/5 and put `DataCoSupplyChainDataset.csv` in `data/` (git-ignored).
4. Run notebooks 01 to 04 in order.

## Notebooks
- `01_data_exploration`: loads and inspects the data
- `02_classifiers`: 9 classifiers (accuracy, recall, F1)
- `03_regressors`: 7 regressors (MAE, RMSE)
- `04_neural_networks`: PyTorch networks for all four targets

All notebooks use the same 20,000-row random sample (seed 42) and the same 80/20 train/test split, so results are comparable.

## Results

### Classification: fraud
| Model | Accuracy | Recall | F1 |
|---|---|---|---|
| XGBoost | 1.000 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 |
| Decision Tree | 1.000 | 1.000 | 1.000 |
| Extra Trees | 0.996 | 0.826 | 0.905 |
| Gaussian NB | 0.980 | 0.120 | 0.214 |
| Neural network | 0.977 | 0.011 | 0.022 |
| Logistic Regression | 0.977 | 0.000 | 0.000 |
| LDA | 0.977 | 0.000 | 0.000 |
| SVM | 0.977 | 0.000 | 0.000 |
| KNN | 0.976 | 0.000 | 0.000 |

### Classification: late delivery
| Model | Accuracy | Recall | F1 |
|---|---|---|---|
| Random Forest | 1.000 | 1.000 | 1.000 |
| XGBoost | 1.000 | 1.000 | 1.000 |
| Decision Tree | 1.000 | 1.000 | 1.000 |
| Extra Trees | 0.995 | 1.000 | 0.996 |
| Neural network | 0.989 | 0.996 | 0.990 |
| LDA | 0.970 | 0.980 | 0.973 |
| Gaussian NB | 0.884 | 0.911 | 0.897 |
| SVM | 0.555 | 1.000 | 0.713 |
| Logistic Regression | 0.558 | 0.955 | 0.706 |
| KNN | 0.561 | 0.619 | 0.610 |

### Regression: quantity
| Model | MAE | RMSE |
|---|---|---|
| Decision Tree | 0.0003 | 0.0158 |
| XGBoost | 0.0007 | 0.0059 |
| Random Forest | 0.0023 | 0.0197 |
| LightGBM | 0.0037 | 0.0198 |
| Neural network | 0.0232 | 0.0748 |
| Ridge | 0.3487 | 0.5321 |
| Linear Regression | 0.3488 | 0.5321 |
| Lasso | 0.3530 | 0.5449 |

### Regression: sales per customer
| Model | MAE | RMSE |
|---|---|---|
| Ridge | 0.0002 | 0.0005 |
| Linear Regression | 0.0002 | 0.0005 |
| Random Forest | 0.0288 | 0.3487 |
| Decision Tree | 0.0350 | 0.6906 |
| Lasso | 0.0375 | 0.0500 |
| XGBoost | 0.2503 | 1.1505 |
| LightGBM | 0.3103 | 1.2996 |
| Neural network | 0.5064 | 0.7204 |

## Findings
- Tree models (Random Forest, XGBoost, Decision Tree) scored perfectly on both classification tasks because of data leakage, not because they are better models.
- SVM, KNN and Logistic Regression did poorly on late delivery partly because the baseline notebooks do not scale features. The neural network used StandardScaler and scored 0.99, so part of that gap comes from preprocessing, not model type.
- Fraud is only about 2% of orders. Logistic Regression, LDA, SVM, KNN and the neural network almost never predicted fraud (recall 0 to 0.01), so their 97.7% accuracy is misleading.
- On quantity, the neural network (MAE 0.023) beat the linear models (about 0.35) but not the tree models (MAE 0.0003 to 0.004).
- On sales, linear models were near-perfect (MAE 0.0002) because sales is almost a linear function of price, discount and total columns. The neural network had the highest MAE of all eight models (0.51), so it did not beat the baselines on regression.
- Overall, the neural network was competitive on late delivery but did not outperform the simpler models on fraud or regression.

## Limitations
- A 20,000-row random sample is used for speed, with a fixed random seed (42).
- `Order Status` stays in the fraud features and `Fraud` is built from it, which explains the perfect tree scores.
- Shipping-days columns make late-delivery scores very high.
- Price, discount and total columns make sales and quantity almost predictable, inflating regression scores.
- The neural networks are small (two hidden layers) and use default settings with no tuning, so they may be under-optimised.
- Possible fixes not yet tried: remove leaky columns, add class weights for fraud, scale features for all models.

## Version control: centralized/local vs distributed
| | Centralized (e.g. SVN) | Local (e.g. RCS) | Distributed (Git) |
|---|---|---|---|
| Repository | One central server | Only on one machine | Every user has a full copy |
| Offline work | Limited, needs the server | Yes, but single user | Full: commit, branch, view history |
| Collaboration | Through the server | None | Branches, pull requests, merges |
| Failure risk | Server loss can lose history | Disk loss loses everything | Any clone can restore the repo |
| Branching | Heavier | Minimal | Cheap and fast |

## Team workflow
Tosh built the baseline (data loading, 9 classifiers, 7 regressors) on the `model-development` branch and merged it by pull request. Michelle fixed the notebooks, built the neural network notebook and this README on `michelle-neural-networks`, and submitted them by pull request.
