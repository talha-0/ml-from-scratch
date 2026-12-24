# Assignment 1: Decision trees

A decision tree classifier for numeric features, with entropy as the impurity measure and midpoints between sorted feature values as the candidate splits.

## Files

- `src/DecisionTree.py`: the tree class. I wrote `_train`, `_predict` and `accuracy_score`. The constructor, `train`, `predict` and the visualization and tree walk methods are starter code.
- `src/utils.py`: I wrote `entropy`, `information_gain`, `best_split_for_feature` and `best_feature_to_split_on`. The dataset loaders and plotting functions below the `DO NOT MODIFY BELOW` line are starter code.
- `src/analysis.py`: the five experiments. The function outlines and docstrings are starter code and I filled in the bodies.

`DecisionTreeNode.py` (starter code, unchanged) and the datasets are not included. See the main README.

## Results

Numbers as printed by `analysis.py` and reported in my submission.

| Part | Setup | Training accuracy | Validation accuracy |
|------|-------|-------------------|---------------------|
| 1 | Random dataset, unconstrained depth | 1.0 | n/a |
| 2 | Circle dataset, unconstrained depth | 1.0 | 0.93 |
| 3 | Circle dataset, max depth 1 | 0.645 | 0.6 |
| 4 | Max depth tuned from 1 to 20 | best max depth: 4 | |
| 5 | Circle dataset, max depth 4 | 0.975 | 0.95 |

The unconstrained tree memorizes the training set and draws thin strips around single noisy points. Depth 1 can only make one cut, so it underfits. Depth 4 gives the best validation accuracy, and from depth 6 on the validation accuracy stays flat at 0.93 while training accuracy goes to 1.0.

![Accuracy against max depth](images/part4_depth_tuning.png)

Training and validation accuracy for max depth 1 to 20 on the circle dataset.

| Unconstrained depth (validation set) | Max depth 4 (validation set) |
|---|---|
| ![Unconstrained tree on validation data](images/part2_unconstrained_val.png) | ![Depth 4 tree on validation data](images/part5_depth4_val.png) |
