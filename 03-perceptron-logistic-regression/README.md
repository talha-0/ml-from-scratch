# Assignment 3: Perceptron and logistic regression

Two linear classifiers: a perceptron, and logistic regression trained with stochastic gradient descent (one example per update).

## Files

- `src/perceptron.py`: I wrote `train` and `predict`. The constructor is starter code.
- `src/logistic_regression.py`: I wrote `sigmoid`, `log_loss`, `train` and `predict`. The constructor and the clipping line at the top of `log_loss` are starter code. Training stops early when the epoch loss stops going down and goes back to the weights from the previous epoch.
- `src/analysis.py`: the three experiments, including the ROC curve and the AUC by trapezoid sum. The function outlines and docstrings are starter code and I filled in the bodies.

`utils.py` (starter code, unchanged) and the datasets are not included. See the main README.

## Results

Numbers as printed by `analysis.py` and reported in my submission.

Part 1, perceptron with at most 1000 passes over the data:

| Dataset | Training accuracy | Passes to converge |
|---------|-------------------|--------------------|
| Linearly separable, small margin | 1.0 | 8 |
| Linearly separable, large margin | 1.0 | 2 |
| Not linearly separable | 0.5 | did not converge (1000) |

Part 2, logistic regression with different learning rates:

| Learning rate | Final loss | Epochs | Training accuracy |
|---------------|------------|--------|-------------------|
| 0.00001 | 0.488 | 1000 | 0.85 |
| 0.01 | 0.031 | 1000 | 1.0 |
| 1 | 0.053 | 4 | 0.95 |

Part 3, ROC and AUC on the training set:

| Learning rate | AUC |
|---------------|-----|
| 0.01 | 0.981 |
| 1 | 0.940 |

The perceptron needs fewer passes when the margin is larger, and never settles on data that a line cannot separate. For logistic regression, a learning rate of 0.00001 is too slow to finish in 1000 epochs, 0.01 works well, and 1 takes steps so large that the loss stops improving after 4 epochs.

| ROC, learning rate 0.01 | ROC, learning rate 1 |
|---|---|
| ![ROC curve, learning rate 0.01](images/part3_roc_alpha_0.01.png) | ![ROC curve, learning rate 1](images/part3_roc_alpha_1.png) |

| Loss, learning rate 0.01 | Loss, learning rate 1 |
|---|---|
| ![Loss curve, learning rate 0.01](images/part2_loss_alpha_0.01.png) | ![Loss curve, learning rate 1](images/part2_loss_alpha_1.png) |
