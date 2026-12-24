# Assignment 4: Support vector machines

An SVM where training is set up as a quadratic program and handed to the `cvxopt` solver. There are three formulations: primal with a hard margin, primal with a soft margin, and the dual with kernels.

## Files

- `src/svm.py`: I wrote the four functions marked `TODO`: `train_primal_hard_margin`, `train_primal_soft_margin`, `train_dual` (these build the P, q, G, h, A, b matrices for the solver) and `compute_kernel_matrix` (linear, polynomial and RBF). The constructor, `train` (the solver call and reading the weights and bias back out of the solution) and `predict` are starter code.
- `src/analysis.py`: the three experiments. The function outlines and docstrings are starter code and I filled in the bodies.

`utils.py` (starter code, unchanged) and the datasets are not included. See the main README.

## Results

Numbers as printed by `analysis.py` and reported in my submission.

Part 1, primal form with a hard margin:

| Dataset | Training accuracy |
|---------|-------------------|
| Linearly separable | 1.0 |
| Linearly separable with outliers | 1.0 |
| Not linearly separable | no solution (the constraints cannot all be met) |

Part 2, primal form with a soft margin, C from 0.0001 to 10000 in powers of 10:

| C | Training accuracy | Validation accuracy |
|---|-------------------|---------------------|
| 0.0001 | 0.502 | 0.505 |
| 0.001 (best) | 0.995 | 0.935 |
| 10000 | 1.0 | 0.85 |

Part 3, dual form with a soft margin and C=0.1 on the data that is not linearly separable:

| Kernel | Training accuracy |
|--------|-------------------|
| Linear | 0.69 |
| Polynomial, degree 2, gamma 1 | 1.0 |
| RBF, gamma 1 | 1.0 |

With a hard margin, one outlier is enough to swing the boundary, and data that a line cannot split has no solution at all. The soft margin fixes both. A very small C underfits, and a very large C behaves like the hard margin again and loses validation accuracy.

| Linear kernel | Polynomial kernel | RBF kernel |
|---|---|---|
| ![Linear kernel](images/part3_linear_kernel.png) | ![Polynomial kernel](images/part3_polynomial_kernel.png) | ![RBF kernel](images/part3_rbf_kernel.png) |

![Accuracy against log10(C)](images/part2_C_tuning.png)

Training and validation accuracy for each value of C.
