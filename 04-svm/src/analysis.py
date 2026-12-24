from os.path import join, dirname, abspath, exists
from os import mkdir
from svm import SVM
from utils import load_linearly_separable_dataset, load_linearly_separable_with_outliers_dataset, plot_decision_boundary, \
					accuracy_score, load_non_linearly_separable_dataset, load_soft_margin_dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)


def part1():

	"""
	In this problem you will explore how solving the primal form of svm with a hard margin performs on different datasets.

	1) Train three svm models (primal formulation and hard margin) on three separate datasets that I have provided for you. 
	A linearly separable dataset, a linearly separable dataset with outliers, and a non-linearly separable dataset.
	
	2) For each model, create a figure of the decision boundary overlayed on the training dataset using the plot_decision_boundary 
	function provided for you in utils.py.
	
	3) For each model, print to the console the accuracy achieved on the training dataset. You may use the accuracy_score function 
	provided for you in utils.py.

	"""

	# load datasets
	X_linearly_separable, y_linearly_separable = load_linearly_separable_dataset()
	X_linearly_separable_with_outliers, y_linearly_separable_with_outliers = load_linearly_separable_with_outliers_dataset()
	X_non_linearly_separable, y_non_linearly_separable = load_non_linearly_separable_dataset()

	# accuracies to be printed
	linearly_separable_acc, linearly_separable_with_outliers_acc, non_linearly_separable_acc = 0, 0, 0

	# instantiate figures
	fig_linearly_separable, fig_linearly_separable_with_outliers, fig_non_linearly_separable = plt.figure(), plt.figure(), plt.figure()


	# TODO
	svm_ls = SVM(formulation_type='primal', margin_type='hard')
	svm_ls.train(X_linearly_separable, y_linearly_separable)
	linearly_separable_acc = accuracy_score(y_linearly_separable, svm_ls.predict(X_linearly_separable))
	fig_linearly_separable = plot_decision_boundary(
		X_linearly_separable,
		y_linearly_separable, 
		svm_ls,
        title=f'Primal Hard Margin - Linearly Separable (acc={np.round(linearly_separable_acc,3)})'
	)

	svm_out = SVM(formulation_type='primal', margin_type='hard')
	svm_out.train(X_linearly_separable_with_outliers, y_linearly_separable_with_outliers)
	linearly_separable_with_outliers_acc = accuracy_score(y_linearly_separable_with_outliers,svm_out.predict(X_linearly_separable_with_outliers))
	fig_linearly_separable_with_outliers = plot_decision_boundary(
		X_linearly_separable_with_outliers,
		y_linearly_separable_with_outliers,
		svm_out,
		title=f'Primal Hard Margin - With Outliers (acc={np.round(linearly_separable_with_outliers_acc,3)})'
	)

	svm_nonlin = SVM(formulation_type='primal', margin_type='hard')
	svm_nonlin.train(X_non_linearly_separable, y_non_linearly_separable)
	non_linearly_separable_acc = accuracy_score(y_non_linearly_separable, svm_nonlin.predict(X_non_linearly_separable))
	fig_non_linearly_separable = plot_decision_boundary(
		X_non_linearly_separable, 
		y_non_linearly_separable,
        svm_nonlin,
        title=f'Primal Hard Margin - Nonlinear Data (acc={np.round(non_linearly_separable_acc,3)})'
	)
	
	# save figures
	fig_linearly_separable.savefig(join(plots_directory, 'part1_linearly_separable.png'))
	fig_linearly_separable_with_outliers.savefig(join(plots_directory, 'part1_linearly_separable_with_outliers.png'))
	fig_non_linearly_separable.savefig(join(plots_directory, 'part1_non_linearly_separable.png'))


	# print accuracy
	print(f'Part 1 - Linearly Separable Accuracy: {linearly_separable_acc}')
	print(f'Part 1 - Linearly Separable with Outliers Accuracy: {linearly_separable_with_outliers_acc}')
	print(f'Part 1 - Non Linearly Separable Accuracy: {non_linearly_separable_acc}')


def part2():

	"""
	Perform hyperparameter tuning for C on the provided soft margin dataset. 

	1) For the provided soft margin dataset, create a hyperparameter tuning curve for C. Use the primal SVM formulation with a soft margin,
	varying C by powers of 10 from 10^-4 to 10^4. (e.g [.0001,.001, .01, .1, 1, 10, 100, 1000, 10000]). Your figure should contain line 
	plots both for training and validation accuracy. Plot log_1O(C) on the x-axis.
	
	2) Choose the optimal C. Print to the console this optimal C value.

	3) Using the plot_decision_boundary provided in utils.py, create three decision boundary figures. One for C=10^-4, one for your optimal C, 
	and one for C=10^4. The decision boundaries should be overlayed on the training dataset. Print to the console and report the 
	training and validation accuracies for these three models.

	4) Only for your optimal C model, create another decision boundary figure overlayed on the validation set.

	"""

	# load circle dataset
	X_train, y_train, X_val, y_val = load_soft_margin_dataset()

	# values to be printed
	optimal_C = 0
	training_accuracy_small_C, validation_accuracy_small_C = 0, 0
	training_accuracy_optimal_C, validation_accuracy_optimal_C = 0, 0
	training_accuracy_large_C, validation_accuracy_large_C = 0, 0


	# instantiate figures
	fig_hyperparameter_tuning = plt.figure()
	fig_small_c_training, fig_optimal_c_training, fig_large_c_training, fig_optimal_c_validation = plt.figure(), plt.figure(), plt.figure(), plt.figure()



	# TODO
	C_values = [10.0 ** k for k in range(-4, 5)]
	train_accs = []
	val_accs = []

	for C in C_values:
		svm_c = SVM(formulation_type='primal', margin_type='soft', C=C)
		svm_c.train(X_train, y_train)
		train_pred = svm_c.predict(X_train)
		val_pred = svm_c.predict(X_val)
		train_accs.append(accuracy_score(y_train, train_pred))
		val_accs.append(accuracy_score(y_val, val_pred))

	train_accs = np.array(train_accs)
	val_accs = np.array(val_accs)

	best_idx = int(np.argmax(val_accs))
	optimal_C = C_values[best_idx]

	logC = np.log10(C_values)
	ax = fig_hyperparameter_tuning.add_subplot(1, 1, 1)
	ax.plot(logC, train_accs, marker='o', label='Training Accuracy')
	ax.plot(logC, val_accs, marker='o', label='Validation Accuracy')
	ax.set_xlabel('log10(C)')
	ax.set_ylabel('Accuracy')
	ax.set_title('Hyperparameter Tuning: C (primal soft-margin)')
	ax.set_xticks(logC)
	ax.grid(True, linestyle='--', alpha=0.5)
	ax.legend()

	svm_small = SVM(formulation_type='primal', margin_type='soft', C=10**(-4))
	svm_small.train(X_train, y_train)
	training_accuracy_small_C = accuracy_score(y_train, svm_small.predict(X_train))
	validation_accuracy_small_C = accuracy_score(y_val, svm_small.predict(X_val))
	fig_small_c_training = plot_decision_boundary(X_train, y_train, svm_small,
													title=f'Primal Soft Margin C=1e-4 (train={np.round(training_accuracy_small_C,3)})')

	svm_opt = SVM(formulation_type='primal', margin_type='soft', C=optimal_C)
	svm_opt.train(X_train, y_train)
	training_accuracy_optimal_C = accuracy_score(y_train, svm_opt.predict(X_train))
	validation_accuracy_optimal_C = accuracy_score(y_val, svm_opt.predict(X_val))
	fig_optimal_c_training = plot_decision_boundary(X_train, y_train, svm_opt,
													title=f'Primal Soft Margin C={optimal_C} (train={np.round(training_accuracy_optimal_C,3)}, val={np.round(validation_accuracy_optimal_C,3)})')

	svm_large = SVM(formulation_type='primal', margin_type='soft', C=10000.0)
	svm_large.train(X_train, y_train)
	training_accuracy_large_C = accuracy_score(y_train, svm_large.predict(X_train))
	validation_accuracy_large_C = accuracy_score(y_val, svm_large.predict(X_val))
	fig_large_c_training = plot_decision_boundary(X_train, y_train, svm_large,
													title=f'Primal Soft Margin C=1e4 (train={np.round(training_accuracy_large_C,3)})')

	fig_optimal_c_validation = plot_decision_boundary(X_val, y_val, svm_opt,
                                                     title=f'Primal Soft Margin C={optimal_C} (validation set acc={np.round(validation_accuracy_optimal_C,3)})')

	# save figures
	fig_hyperparameter_tuning.savefig(join(plots_directory, 'part2_hyperparameter_tuning_plot.png'))
	fig_small_c_training.savefig(join(plots_directory, 'part2_C=.0001.png'))
	fig_optimal_c_training.savefig(join(plots_directory, f'part2_C={optimal_C}.png'))
	fig_large_c_training.savefig(join(plots_directory, f'part2_C=10000.png'))
	fig_optimal_c_validation.savefig(join(plots_directory, f'part2_optimal_C_validation.png'))

	# print to console
	print('Part 2 - Optimal C:', optimal_C)
	print(f'Part 2 - Training Accuracy (C=.0001): {np.round(training_accuracy_small_C,3)}')
	print(f'Part 2 - Validation Accuracy (C=.0001): {np.round(validation_accuracy_small_C,3)}')
	print(f'Part 2 - Training Accuracy (C={optimal_C}): {np.round(training_accuracy_optimal_C,3)}')
	print(f'Part 2 - Validation Accuracy (C={optimal_C}): {np.round(validation_accuracy_optimal_C,3)}')
	print(f'Part 2 - Training Accuracy (C=10000): {np.round(training_accuracy_large_C,3)}')
	print(f'Part 2 - Validation Accuracy (C=10000): {np.round(validation_accuracy_large_C,3)}')



	

def part3():

	"""
	In this problem you will explore how solving the dual form of svm with kernels performs on non-linearly separable datasets.

	For the provided non-linearly separable datasets. Train the following svms described below. For each model, create a 
	figure of the decision boundary overlayed on the training dataset using the plot_decision_boundary function provided for 
	you in utils.py and print to the console the accuracy achieved on the training dataset. You may use the accuracy_score function 
	provided for you in utils.py.

		1) dual formulation, soft margin, C=.1, kernel=linear
		2) dual formulation, soft margin, C=.1, kernel=polynomial, degree=2, gamma=1
		3) dual formulation, soft margin, C=.1, kernel=rbf, gamma=1
  
	"""

	# load dataset
	X_non_linearly_separable, y_non_linearly_separable = load_non_linearly_separable_dataset()

	# accuracies to be printed
	linear_kernel_acc, poly_kernel_acc, rbf_kernel_acc = 0, 0, 0

	# instantiate figures
	fig_linear_kernel, fig_poly_kernel, fig_rbf_kernel = plt.figure(), plt.figure(), plt.figure()



	# TODO
	C_dual = 0.1

    # 1) linear kernel
	svm_dual_linear = SVM(formulation_type='dual', margin_type='soft', C=C_dual, kernel='linear')
	svm_dual_linear.train(X_non_linearly_separable, y_non_linearly_separable)
	linear_kernel_acc = accuracy_score(y_non_linearly_separable, svm_dual_linear.predict(X_non_linearly_separable))
	fig_linear_kernel = plot_decision_boundary(X_non_linearly_separable, y_non_linearly_separable,
												svm_dual_linear,
												title=f'Dual Soft Margin - Linear Kernel (C={C_dual}, acc={np.round(linear_kernel_acc,3)})')

	# 2) polynomial kernel degree=2 gamma=1
	svm_dual_poly = SVM(formulation_type='dual', margin_type='soft', C=C_dual, kernel='polynomial', degree=2, gamma=1.0)
	svm_dual_poly.train(X_non_linearly_separable, y_non_linearly_separable)
	poly_kernel_acc = accuracy_score(y_non_linearly_separable, svm_dual_poly.predict(X_non_linearly_separable))
	fig_poly_kernel = plot_decision_boundary(X_non_linearly_separable, y_non_linearly_separable,
											svm_dual_poly,
											title=f'Dual Soft Margin - Poly Kernel (deg=2,gamma=1,C={C_dual}, acc={np.round(poly_kernel_acc,3)})')

	# 3) rbf kernel gamma=1
	svm_dual_rbf = SVM(formulation_type='dual', margin_type='soft', C=C_dual, kernel='rbf', gamma=1.0)
	svm_dual_rbf.train(X_non_linearly_separable, y_non_linearly_separable)
	rbf_kernel_acc = accuracy_score(y_non_linearly_separable, svm_dual_rbf.predict(X_non_linearly_separable))
	fig_rbf_kernel = plot_decision_boundary(X_non_linearly_separable, y_non_linearly_separable,
											svm_dual_rbf,
											title=f'Dual Soft Margin - RBF Kernel (gamma=1,C={C_dual}, acc={np.round(rbf_kernel_acc,3)})')



	# save figures
	fig_linear_kernel.savefig(join(plots_directory, 'part3_linear_kernel.png'))
	fig_poly_kernel.savefig(join(plots_directory, 'part3_poly_kernel.png'))
	fig_rbf_kernel.savefig(join(plots_directory, 'part3_rbf_kernel.png'))

	# print accuracy
	print(f'Part 3 - Linear Kernel Accuracy: {linear_kernel_acc}')
	print(f'Part 3 - Polynomial Kernel Accuracy: {poly_kernel_acc}')
	print(f'Part 3 - RBF Kernel Accuracy: {rbf_kernel_acc}')
	

if __name__ == '__main__':

	part1()
	part2()
	part3()

