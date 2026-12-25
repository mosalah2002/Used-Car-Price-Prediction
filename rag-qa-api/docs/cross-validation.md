# Cross-validation and tuning
## K-fold cross-validation
The training data is split into k folds. The model is trained k times, each time holding out a different fold, and the scores are averaged. Stratified folds keep class proportions the same. Time series need ordered splits so the future never predicts the past.
## Hyperparameter search
Grid search tries every combination. Random search samples combinations and often finds good settings faster when only a few hyperparameters matter.
