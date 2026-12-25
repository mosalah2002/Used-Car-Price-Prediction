# Data splitting and leakage
## Train, validation and test sets
The training set fits the model parameters. The validation set is used to choose between models and hyperparameters. The test set is touched once, at the end, to estimate performance on unseen data.
## Data leakage
Leakage happens when information from outside the training data reaches the model, such as fitting a scaler on the full dataset or keeping duplicate rows in both train and test. Scores look excellent offline and collapse in production. Fit every preprocessing step on training data only, ideally inside a Pipeline.
