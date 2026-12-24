from os.path import join, dirname, abspath, exists
from os import mkdir
from perceptron import Perceptron
from logistic_regression import LogisticRegression
from utils import load_linearly_separable_small_margin_dataset, load_linearly_separable_large_margin_dataset, \
					plot_decision_boundary, accuracy_score, load_non_linear_dataset, load_log_reg_dataset, \
					load_roc_dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)


def part1(max_iters=1000):

	"""
	In this problem you will explore the effect of the margin on the convergence of the 
	perceptron training algorithm. Follow the instructions below.

	- Train three perceptron models on three separate datasets that I have provided for you. 
	  Two datasets are linearly separable, one having a larger margin than the other. 
	  The third dataset is not linearly separable. 
	- Use the default value for the hyperparameter max_iters of 1000.
	- For each model, create a figure of the decision boundary overlayed on the dataset using the plot_decision_boundary 
	  function provided for you in utils.py.
	- For each model, print to the console both the accuracy achieved on the training dataset, as well as the number of iterations 
	  that was needed to converge. You may use the accuracy_score function provided for you in utils.py.

  
	"""

	# load datasets
	X_small_margin, y_small_margin = load_linearly_separable_small_margin_dataset()
	X_large_margin, y_large_margin = load_linearly_separable_large_margin_dataset()
	X_non_linear, y_non_linear= load_non_linear_dataset()

	# values to be printed
	small_margin_acc, large_margin_acc, non_linear_acc = 0, 0, 0
	small_margin_iters, large_margin_iters, non_linear_iters = 0, 0, 0

	p_small = Perceptron(max_iters=max_iters)
	p_small.train(X_small_margin, y_small_margin)
	y_pred_small = p_small.predict(X_small_margin)
	small_margin_acc = accuracy_score(y_small_margin, y_pred_small)
	small_margin_iters = int(p_small.num_iterations) if p_small.num_iterations is not None else 0
	fig_small_margin = plot_decision_boundary(X_small_margin, y_small_margin, p_small,
											  title=f'Perceptron Small Margin (iters={small_margin_iters}, acc={small_margin_acc:.3f})')

	p_large = Perceptron(max_iters=max_iters)
	p_large.train(X_large_margin, y_large_margin)
	y_pred_large = p_large.predict(X_large_margin)
	large_margin_acc = accuracy_score(y_large_margin, y_pred_large)
	large_margin_iters = int(p_large.num_iterations) if p_large.num_iterations is not None else 0
	fig_large_margin = plot_decision_boundary(X_large_margin, y_large_margin, p_large,
											  title=f'Perceptron Large Margin (iters={large_margin_iters}, acc={large_margin_acc:.3f})')

	p_non = Perceptron(max_iters=max_iters)
	p_non.train(X_non_linear, y_non_linear)
	y_pred_non = p_non.predict(X_non_linear)
	non_linear_acc = accuracy_score(y_non_linear, y_pred_non)
	non_linear_iters = int(p_non.num_iterations) if p_non.num_iterations is not None else 0
	fig_non_linear = plot_decision_boundary(X_non_linear, y_non_linear, p_non,
											title=f'Perceptron Non-linear (iters={non_linear_iters}, acc={non_linear_acc:.3f})')
	
	# save figures
	fig_small_margin.savefig(join(plots_directory, 'part1_small_margin.png'))
	fig_large_margin.savefig(join(plots_directory, 'part1_large_margin.png'))
	fig_non_linear.savefig(join(plots_directory, 'part1_non_linear.png'))

	# print accuracy and iterations
	print(f'Part 1 - Linearly Separable Small Margin Accuracy: {np.round(small_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Small Margin Iterations: {small_margin_iters}')
	print(f'Part 1 - Linearly Separable Large Margin Accuracy: {np.round(large_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Large Margin Iterations: {large_margin_iters}')
	print(f'Part 1 - Non Linear Dataset Accuracy: {np.round(non_linear_acc, 3)}')
	print(f'Part 1 - Non Linear Dataset Iterations: {non_linear_iters}')


def part2(alphas=[.00001, .01, 1], max_iters=1000):

	"""
	In this problem you will explore the effects of the learning rate on the convergence of
	the logistic regression training algorithm. Follow the instructions below.

	- Train three logistic regression models, all on the provided log reg dataset. 
	  For each model use different learning rate values: .00001, .01, 1. Use the default 
	  value for the hyperparemeter max_iters of 1000.
	- For each model, create a figure for the decision boundary overlayed on the dataset 
	  using the plot_decision_boundary function provided for you in utils.py.
	- For each model, create a loss curve figure in which you will plot the training loss for each epoch. 
	  The y-axis should be the loss and the x-axis should be the epoch (iteration) number.
	- For each model, print to the console the loss on the training dataset, 
	  the number of epochs (iterations) needed to converge, and the accuracy on the training dataset.

	"""

	# load datasets
	X, y = load_log_reg_dataset()

	# values to be printed
	small_margin_acc, large_margin_acc, non_linear_acc = 0, 0, 0
	small_margin_iters, large_margin_iters, non_linear_iters = 0, 0, 0
	acc_a, acc_b, acc_c = 0, 0, 0
	n_iters_a, n_iters_b, n_iters_c = 0, 0, 0
	loss_a, loss_b, loss_c = 0, 0, 0

	# instantiate figures
	fig_loss_curve_a, fig_loss_curve_b, fig_loss_curve_c = plt.figure(), plt.figure(), plt.figure()
	fig_decision_boundary_a, fig_decision_boundary_b, fig_decision_boundary_c = plt.figure(), plt.figure(), plt.figure()



	# alpha a = .00001
	model_a = LogisticRegression(max_iters=max_iters, alpha=alphas[0])
	model_a.train(X, y)
	n_iters_a = len(model_a.training_loss_per_epoch)
	loss_a = model_a.training_loss_per_epoch[-1] if n_iters_a > 0 else 0.0
	y_pred_a = model_a.predict(X)
	acc_a = accuracy_score(y, y_pred_a)
	fig_decision_boundary_a = plot_decision_boundary(X, y, model_a,
													title=f'LogReg alpha={alphas[0]} (iters={n_iters_a}, acc={acc_a:.3f})')

	fig_loss_curve_a, ax_a = plt.figure(), None
	fig_loss_curve_a, ax_a = fig_loss_curve_a, fig_loss_curve_a.add_subplot(1,1,1)
	if n_iters_a > 0:
		ax_a.plot(np.arange(1, n_iters_a+1), model_a.training_loss_per_epoch)
	ax_a.set_xlabel('Epoch')
	ax_a.set_ylabel('Loss')
	ax_a.set_title(f'Loss curve alpha={alphas[0]}')

	# alpha b = .01
	model_b = LogisticRegression(max_iters=max_iters, alpha=alphas[1])
	model_b.train(X, y)
	n_iters_b = len(model_b.training_loss_per_epoch)
	loss_b = model_b.training_loss_per_epoch[-1] if n_iters_b > 0 else 0.0
	y_pred_b = model_b.predict(X)
	acc_b = accuracy_score(y, y_pred_b)
	fig_decision_boundary_b = plot_decision_boundary(X, y, model_b,
													title=f'LogReg alpha={alphas[1]} (iters={n_iters_b}, acc={acc_b:.3f})')

	fig_loss_curve_b, ax_b = plt.figure(), None
	fig_loss_curve_b, ax_b = fig_loss_curve_b, fig_loss_curve_b.add_subplot(1,1,1)
	if n_iters_b > 0:
		ax_b.plot(np.arange(1, n_iters_b+1), model_b.training_loss_per_epoch)
	ax_b.set_xlabel('Epoch')
	ax_b.set_ylabel('Loss')
	ax_b.set_title(f'Loss curve alpha={alphas[1]}')

	# alpha c = 1
	model_c = LogisticRegression(max_iters=max_iters, alpha=alphas[2])
	model_c.train(X, y)
	n_iters_c = len(model_c.training_loss_per_epoch)
	loss_c = model_c.training_loss_per_epoch[-1] if n_iters_c > 0 else 0.0
	y_pred_c = model_c.predict(X)
	acc_c = accuracy_score(y, y_pred_c)
	fig_decision_boundary_c = plot_decision_boundary(X, y, model_c,
													title=f'LogReg alpha={alphas[2]} (iters={n_iters_c}, acc={acc_c:.3f})')

	fig_loss_curve_c, ax_c = plt.figure(), None
	fig_loss_curve_c, ax_c = fig_loss_curve_c, fig_loss_curve_c.add_subplot(1,1,1)
	if n_iters_c > 0:
		ax_c.plot(np.arange(1, n_iters_c+1), model_c.training_loss_per_epoch)
	ax_c.set_xlabel('Epoch')
	ax_c.set_ylabel('Loss')
	ax_c.set_title(f'Loss curve alpha={alphas[2]}')
	

	# save loss curve figures
	fig_loss_curve_a.savefig(join(plots_directory, 'part2_loss_curve_alpha=.00001.png'))
	fig_loss_curve_b.savefig(join(plots_directory, 'part2_loss_curve_alpha=.01.png'))
	fig_loss_curve_c.savefig(join(plots_directory, 'part2_loss_curve_alpha=.1.png'))
	
	# save decision boundary figures
	fig_decision_boundary_a.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.00001.png'))
	fig_decision_boundary_b.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.01.png'))
	fig_decision_boundary_c.savefig(join(plots_directory, 'part2_decision_boundary_alpha=1.png'))

	# print results
	print(f'Part 2 - alpha=.00001 Loss: {np.round(loss_a,3)}')
	print(f'Part 2 - alpha=.00001 # Epochs: {n_iters_a}')
	print(f'Part 2 - alpha=.00001 Training Accuracy: {np.round(acc_a, 3)}')
	print(f'Part 2 - alpha=.01 Loss: {np.round(loss_b, 3)}')
	print(f'Part 2 - alpha=.01 # Epochs: {n_iters_b}')
	print(f'Part 2 - alpha=.01 Training Accuracy: {np.round(acc_b, 3)}')
	print(f'Part 2 - alpha=1 Loss: {np.round(loss_c, 3)}')
	print(f'Part 2 - alpha=1 # Epochs: {n_iters_c}')
	print(f'Part 2 - alpha=1 Training Accuracy: {np.round(acc_c, 3)}')




def part3(alphas=[.01,1], max_iters=1000):

	"""
	In this problem you will generate ROC curves and compute the AUC score.

	- Train two logistic regression models on the roc dataset with the following learning rates: .01, 1. 
	  Use the default value for the hyperparemeter max_iters of 1000.
	- For each model compute the true positive rate and false positive rate on the training set for 100
	  thresholds, evenly spaced between 0 and 1, inclusive.
	- For each model, create an ROC figure as a line plot with false positive rate on the x-axis
	  and true positive rate on the y-axis.
	- For each model, compute and print to the console the AUC score using a trapezoidal sum

	"""

	# load dataset
	X, y = load_roc_dataset()

	# values to be printed
	auc_small_alpha, auc_large_alpha= 0, 0

	model_small = LogisticRegression(max_iters=max_iters, alpha=alphas[0])
	model_small.train(X, y)
	probs_small = model_small.sigmoid(np.dot(X, model_small.w) + model_small.b)

	model_large = LogisticRegression(max_iters=max_iters, alpha=alphas[1])
	model_large.train(X, y)
	probs_large = model_large.sigmoid(np.dot(X, model_large.w) + model_large.b)

	thresholds = np.linspace(0.0, 1.0, 100)

	fpr_small = []
	tpr_small = []
	P = np.sum(y == 1)
	N = np.sum(y == 0)
	for t in thresholds:
		pred = (probs_small >= t).astype(int)
		TP = np.sum((pred == 1) & (y == 1))
		FP = np.sum((pred == 1) & (y == 0))
		tpr_small.append(TP / P if P > 0 else 0.0)
		fpr_small.append(FP / N if N > 0 else 0.0)

	fpr_large = []
	tpr_large = []
	for t in thresholds:
		pred = (probs_large >= t).astype(int)
		TP = np.sum((pred == 1) & (y == 1))
		FP = np.sum((pred == 1) & (y == 0))
		tpr_large.append(TP / P if P > 0 else 0.0)
		fpr_large.append(FP / N if N > 0 else 0.0)

	fpr_small, tpr_small = zip(*sorted(zip(fpr_small, tpr_small)))
	fpr_large, tpr_large = zip(*sorted(zip(fpr_large, tpr_large)))
	auc_small_alpha = float(np.trapezoid(tpr_small, fpr_small))
	auc_large_alpha = float(np.trapezoid(tpr_large, fpr_large))

	fig_roc_curve_a, ax_a = plt.figure(), None
	fig_roc_curve_a, ax_a = fig_roc_curve_a, fig_roc_curve_a.add_subplot(1,1,1)
	ax_a.plot(fpr_small, tpr_small)
	ax_a.set_xlabel('False Positive Rate')
	ax_a.set_ylabel('True Positive Rate')
	ax_a.set_title(f'ROC alpha={alphas[0]} (AUC={auc_small_alpha:.3f})')

	fig_roc_curve_b, ax_b = plt.figure(), None
	fig_roc_curve_b, ax_b = fig_roc_curve_b, fig_roc_curve_b.add_subplot(1,1,1)
	ax_b.plot(fpr_large, tpr_large)
	ax_b.set_xlabel('False Positive Rate')
	ax_b.set_ylabel('True Positive Rate')
	ax_b.set_title(f'ROC alpha={alphas[1]} (AUC={auc_large_alpha:.3f})')


	# save figures
	fig_roc_curve_a.savefig(join(plots_directory, f'part3_roc_curve_alpha=.01.png'))
	fig_roc_curve_b.savefig(join(plots_directory, f'part3_roc_curve_alpha=1.png'))

	
	# print results
	print(f'Part 3 - alpha=.01 AUC: {np.round(auc_small_alpha,3)}')
	print(f'Part 3 - alpha=.1 AUC: {np.round(auc_large_alpha,3)}')

	

if __name__ == '__main__':

	part1()
	part2()
	part3()


