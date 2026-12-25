# Classification metrics
## Precision and recall
Precision is the share of predicted positives that are really positive. Recall is the share of real positives that the model found. Favour recall when missing a case is expensive, such as disease screening. Favour precision when false alarms are expensive.
## F1 and ROC-AUC
F1 is the harmonic mean of precision and recall. ROC-AUC measures how well the model ranks positives above negatives across all thresholds. On heavily imbalanced data, accuracy is misleading and the precision-recall curve is more informative.
