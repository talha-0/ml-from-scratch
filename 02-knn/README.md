# Assignment 2: K-nearest neighbors

A KNN classifier with Euclidean distance, plus experiments on choosing k and on evaluating a model on imbalanced data.

## Files

- `src/knn.py`: I wrote `_predict`. The constructor, `train` and `predict` are starter code.
- `src/utils.py`: I wrote `euclidean_distance`, `precision_score`, `recall_score` and `f1_score`. `accuracy_score`, the dataset loaders and the plotting functions are starter code.
- `src/analysis.py`: the experiments. The function outlines and docstrings are starter code and I filled in the bodies. Part 2c uses `KFold` from scikit-learn for the fold indices, as the assignment asked. The KNN model itself is my own code.

The datasets are not included. See the main README.

## Results

Numbers as printed by `analysis.py` and reported in my submission.

| Part | Setup | Result |
|------|-------|--------|
| 1 | Random dataset, k=3 | accuracy 0.667 |
| 2b | Circle dataset, k tuned on the validation set (1 to 100) | best k=33: training 0.87, validation 1.0, test 0.87 |
| 2b | k=1 | training 1.0, validation 0.93 |
| 2b | k=100 | training 0.722, validation 0.71 |
| 2c | Circle dataset, k tuned with 10-fold cross validation | best k=20: mean training 0.883, mean validation 0.875, test 0.88 |
| 3a | Imbalanced dataset | 99% class 0, 1% class 1 |
| 3b | Imbalanced dataset, k=8 | accuracy 0.992, precision 1.0, recall 0.2, F1 0.333 |

Tuning on the single validation set picked k=33 and cross validation picked k=20. The two models end up within 0.01 of each other on the test set. The validation set is small and scored 1.0 for a range of k, so the cross validation estimate (0.875) was the closer guess of the test accuracy.

Part 3 shows why accuracy is the wrong number to look at on imbalanced data: the model is 99.2% accurate but finds only 20% of the class 1 points.

![10-fold cross validation tuning curve](images/part2c_cross_validation_tuning.png)

Mean training and validation accuracy over 10 folds for each k, with one standard deviation shaded.

| k=1 | k=20 | k=100 |
|---|---|---|
| ![k=1](images/part2b_k1.png) | ![k=20](images/part2c_k20.png) | ![k=100](images/part2b_k100.png) |
