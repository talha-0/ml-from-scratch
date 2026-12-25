# ML from scratch: CSC 272 assignments

Project page: https://talha-0.github.io/ml-from-scratch/

The final project of the same course is in its own repo: https://github.com/talha-0/ml-classifier-comparison

These are my four solo programming assignments from CSC 272 (Machine Learning) at Hofstra University. Each one implements a classic classifier in NumPy and then runs a set of experiments on small 2D datasets.

Two things to know before reading the code:

- The assignments were built on starter files from the course. The class layout, function signatures, docstrings with the instructions, the dataset loaders and the plotting helpers came with the starter code. Anything marked `DO NOT MODIFY` is the starter code as given. My work is the parts I had to fill in: the training and prediction logic of each model and the experiment code in each `analysis.py`.
- The models themselves do not use scikit-learn. The only scikit-learn import is `KFold` in the KNN analysis, which the assignment told us to use for the cross validation split. The SVM uses `cvxopt` as the quadratic program solver, and I build the matrices it needs.

## Assignments

| # | Folder | What I implemented | Headline result |
|---|--------|--------------------|-----------------|
| 1 | [01-decision-trees](01-decision-trees) | Entropy, information gain, best split search, recursive tree training and prediction | Best max depth 4 on the circle dataset: 0.975 training and 0.95 validation accuracy |
| 2 | [02-knn](02-knn) | Vectorized Euclidean distance, KNN prediction, precision, recall and F1, tuning k with a validation set and with 10-fold cross validation | Cross validation picked k=20, test accuracy 0.88 |
| 3 | [03-perceptron-logistic-regression](03-perceptron-logistic-regression) | Perceptron training, logistic regression trained with stochastic gradient descent, ROC curve and AUC by trapezoid sum | AUC 0.981 at learning rate 0.01, against 0.940 at learning rate 1 |
| 4 | [04-svm](04-svm) | Primal SVM (hard and soft margin) and dual SVM with linear, polynomial and RBF kernels, each written as a quadratic program for cvxopt | On data a straight line cannot split: linear kernel 0.69, polynomial and RBF kernels 1.0 training accuracy |

All numbers are the ones I reported when I submitted each assignment. Each folder has a short README with the full list of results.

## Figures

The plots below were produced by my `analysis.py` scripts when I did the assignments. They are the same images I put in my submitted reports.

![Training and validation accuracy against max depth for the decision tree](01-decision-trees/images/part4_depth_tuning.png)

Decision tree: validation accuracy peaks at 0.95 at max depth 4, while training accuracy keeps climbing to 1.0.

![10-fold cross validation accuracy against k for KNN](02-knn/images/part2c_cross_validation_tuning.png)

KNN: mean training and validation accuracy over 10 folds for k from 1 to 100, with one standard deviation shaded. The best mean validation accuracy is at k=20.

![ROC curve for logistic regression with learning rate 0.01](03-perceptron-logistic-regression/images/part3_roc_alpha_0.01.png)

Logistic regression: ROC curve on the training set for learning rate 0.01, AUC 0.981.

![Dual SVM with RBF kernel on four clusters](04-svm/images/part3_rbf_kernel.png)

SVM: dual form with an RBF kernel (gamma 1, C 0.1) on four clusters in an XOR pattern, training accuracy 1.0. The linear kernel gets 0.69 on the same data.

## How to reproduce

Use Python 3.9 or newer. The code needs NumPy 2.0 or newer because the AUC code calls `np.trapezoid`.

```
git clone <this repo>
cd ml-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each assignment is run from inside its `src` folder, because the loaders read `../datasets` relative to the folder you run from and the scripts save plots to `../plots`:

```
cd 01-decision-trees/src && python analysis.py && cd ../..
cd 02-knn/src && python analysis.py && cd ../..
cd 03-perceptron-logistic-regression/src && python analysis.py && cd ../..
cd 04-svm/src && python analysis.py && cd ../..
```

What is not in this repo, and what you need to add for the scripts to run end to end:

- The datasets. They are small `.npy` files handed out with each assignment and I have not included them. Each script expects them in a `datasets` folder next to `src` (for example `01-decision-trees/datasets/X_circle_train.npy`). The file names for assignments 1 and 2 are in the `load_*` functions of their `utils.py`.
- `DecisionTreeNode.py` for assignment 1, and `utils.py` for assignments 3 and 4. These were starter files that I did not change, and they are not in this repo. The imports at the top of each file show which functions they have to provide.

Without those files the scripts stop at the first import or at `np.load`. With them, each script prints the numbers listed in that folder's README and writes its figures to a `plots` folder next to `src`. The KNN script is the slow one, since it trains 1000 models for the cross validation part.

The figures in the `images` folders are the plots from my original runs, so you can compare against them.
