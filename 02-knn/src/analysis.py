from os.path import join, dirname, abspath, exists
from os import mkdir
from utils import load_random_dataset, plot_decision_boundary, plot_dataset, accuracy_score,\
				load_circle_dataset, load_imbalanced_dataset, f1_score, precision_score, recall_score
from knn import KNN
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split

# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)


def part1():

	"""
	Train a knn model with n_neighbors=3 on the random dataset. Create a figure of 
	the decision boundary overlayed on the dataset. Print out the accuracy the model
	achieves on the dataset.

	"""

	# load dataset
	X, y = load_random_dataset()

	knn = KNN(n_neighbors=3)
	knn.train(X, y)
 
	fig = plot_decision_boundary(
		X, y,
		model=knn,
		title='Part 1 - Knn (k=3)'
	)

	y_pred = knn.predict(X)
 
	# compute accuracy
	accuracy = accuracy_score(y, y_pred)

	# save figure and print accuracy
	print(f'Part 1 - Accuracy: {np.round(accuracy,3)}')
	fig.savefig(join(plots_directory, 'part1.png'))



def part2a():

	"""
	Create three figures to display the circle dataset using the plot_dataset function

	"""

	# load circle dataset
	X_train, y_train, X_val, y_val, X_test, y_test = load_circle_dataset()

	# save figures
	fig, ax = plot_dataset(
		X_train,
		y_train,
		title='Part 2a - Train'
	)
	fig.savefig(join(plots_directory, 'part2a_train.png'))

	fig, ax = plot_dataset(
		X_val,
		y_val,
		title='Part 2a - Val'
	)
	fig.savefig(join(plots_directory, 'part2a_val.png'))

	fig, ax = plot_dataset(
		X_test,
		y_test,
		title='Part 2a - Test'
	)
	fig.savefig(join(plots_directory, 'part2a_test.png'))


def part2b(min_n_neighbors=1, max_n_neighbors=100):

	"""
	Perform hyperparemeter tuning for n_neighbors on the circle dataset using the 
	provided validation set. 

	1) Create a hyperparameter tuning curve showing both training and validation accuracy
	   varying n_neighbors from 1 to 100, evaluating the models on both the training and validation datasets. 
	   Your figure should contain line plots both for training and validation accuracy. 
	
	2) Choose the optimal n_neighbors which gives the maximum validation accuracy. 
	   If multiple models have the same maximum validation accuracy then choose the 
	   model with the largest n_neighbors value. Print to the console this optimal n_neighbors value.

	3) Using the plot_decision_boundary provided in utils.py, create three decision boundary figures. 
	   One for n_neighbors=1, one for your optimal n_neighbors, and one for n_neighbors=100. 
	   The decision boundary should be overlayed on the training dataset. 
	   Print to the console and report the training and validation accuracies for these three models.

	4) Only for your optimal n_neighbors model, print to the console and report 
	   the accuracy on the testing set.

	"""

	# load circle dataset
	X_train, y_train, X_val, y_val, X_test, y_test = load_circle_dataset()


	optimal_n_neighbors = 0
	training_accuracy_k_1 = 0
	validation_accuracy_k_1 = 0
	training_accuracy_k_optimal = 0
	validation_accuracy_k_optimal = 0
	testing_accuracy_k_optimal = 0
	training_accuracy_k_100 = 0
	validation_accuracy_k_100 = 0
 
	train_accs = []
	val_accs = []

	ks = np.arange(min_n_neighbors, max_n_neighbors+1)

	for k in ks:
		knn = KNN(n_neighbors=k)
		knn.train(X_train, y_train)

		y_train_pred = knn.predict(X_train)
		train_acc = accuracy_score(y_train, y_train_pred)

		y_val_pred = knn.predict(X_val)
		val_acc = accuracy_score(y_val, y_val_pred)

		train_accs.append(train_acc)
		val_accs.append(val_acc)

	train_accs = np.array(train_accs)
	val_accs = np.array(val_accs)

	fig, ax = plt.subplots()
 
	ax.plot(
		ks, train_accs, label='Training Accuracy'
	)
	ax.plot(
		ks, val_accs, label='Validation Accuracy'
	)
	ax.set_xlabel('n_neighbors (k)')
	ax.set_ylabel('Accuracy')
	ax.set_title('Part 2b- Hyperparameter Tuning')
	ax.legend()
	fig.savefig(join(plots_directory, 'part2b_hyperparemeter_tuning_plot.png'))

	# print optimal max depth and save
	max_val = np.max(val_accs)
	candidate_idxs = np.where(val_accs == max_val)[0]
	idx = candidate_idxs[-1]
	optimal_n_neighbors = int(ks[idx])
	print('Part 2b Optimal n_neighbors:', optimal_n_neighbors)
	
	training_accuracy_k_1 = train_accs[0]
	validation_accuracy_k_1 = val_accs[0]
	print(f'Part 2b - Training Accuracy (K=1): {np.round(training_accuracy_k_1,3)}')
	print(f'Part 2b - Validation Accuracy (K=1): {np.round(validation_accuracy_k_1,3)}')	
	knn = KNN(n_neighbors=1)
	knn.train(X_train, y_train)
 
	fig = plot_decision_boundary(
		X_train, y_train,
		model=knn,
		title='Part 2b - Knn (k=1)'
	)
	fig.savefig(join(plots_directory, f'part2b_k=1.png'))
	plt.close(fig)
 
	training_accuracy_k_optimal = train_accs[idx]
	validation_accuracy_k_optimal = val_accs[idx]
	knn = KNN(n_neighbors=optimal_n_neighbors)
	knn.train(X_train, y_train)
	y_pred = knn.predict(X_test)
	testing_accuracy_k_optimal = accuracy_score(y_test, y_pred)
	
	print(f'Part 2b - Training Accuracy (K={optimal_n_neighbors}): {np.round(training_accuracy_k_optimal,3)}')
	print(f'Part 2b - Validation Accuracy (K={optimal_n_neighbors}): {np.round(validation_accuracy_k_optimal,3)}')
	print(f'Part 2b - Testing Accuracy (K={optimal_n_neighbors}): {np.round(testing_accuracy_k_optimal,3)}')
 
	fig = plot_decision_boundary(
		X_train, y_train,
		model=knn,
		title=f'Part 2b - Knn (k={optimal_n_neighbors})'
	)
	fig.savefig(join(plots_directory, f'part2b_k={optimal_n_neighbors}.png'))

	training_accuracy_k_100 = train_accs[-1]
	validation_accuracy_k_100= val_accs[-1]
	print(f'Part 2b - Training Accuracy (K=100): {np.round(training_accuracy_k_100,3)}')
	print(f'Part 2b - Validation Accuracy (K=100): {np.round(validation_accuracy_k_100,3)}')
	knn = KNN(n_neighbors=100)
	knn.train(X_train, y_train)
 
	fig = plot_decision_boundary(
		X_train, y_train,
		model=knn,
		title='Part 2b - Knn (k=100)'
	)
	
	fig.savefig(join(plots_directory, f'part2b_k=100.png'))

	


def part2c(n_folds=10, min_n_neighbors=1, max_n_neighbors=100, random_seed=42):

	"""
	Perform hyperparemeter tuning for n_neighbors on the circle dataset using k-fold cross validation.
	For this part you may completely ignore the provided validation set.

	1) Create a hyperparameter tuning curve using k-fold cross validation with k=10 folds (this is 
	   not the same k as in knn). To accomplish this you are allowed and should use 
	   scikit-learn's KFold split() function. This function works by providing
	   you the training and validation indices for each split. DO NOT SHUFFILE THE DATA.
	   To create this plot you will vary n_neighbors from 1 to 100, but now, instead of just 
	   training one knn model for each value of n_neighbors, you will train k=10 models, training 
	   each model on a different split of the training set and evaluating each model on the training
	   and validation set for that split. So now for each value of n_neighbors you will have 10 training
	   accuracies and 10 validation accuracies. You will need to take the mean and standard deviation of these,
	   where you will use the mean for the line plot and the standard deviation to show error regions
	   using pyplots fill_between function.

	2) Choose the optimal n_neighbors which gives the maximum mean k-fold validation accuracy. 
	   If multiple models have the same mean maximum validation accuracy then choose the 
	   model with the largest n_neighbors value. Print to the console this optimal n_neighbors 
	   value, its mean k-fold training accuracy, and its mean k-fold validation accuracy.

	3) Train a new knn model on the entire training dataset using the optimal 
	   n_neighbors found using cross validation. Print to the console and report the
	   accuracy the model achieves on the test dataset. Using the plot_decision_boundary provided 
	   in utils.py, create a decision boundary figures for this optimal model overlayed on 
	   the training dataset.
	

	"""

	# set random seed
	np.random.seed(42)

	X_train, y_train, _, _, X_test, y_test = load_circle_dataset()

	optimal_n_neighbors = 0
	training_accuracy = 0
	validation_accuracy = 0
	testing_accuracy = 0

	ks = np.arange(min_n_neighbors, max_n_neighbors + 1)

	kf = KFold(
		n_splits=n_folds,
		shuffle=False
	)
	mean_train_accs = []
	std_train_accs = []
	mean_val_accs = []
	std_val_accs = []

	for k in ks:
		fold_train_accs = []
		fold_val_accs = []

		for train_idx, val_idx in kf.split(X_train):
			X_tr = X_train[train_idx]
			y_tr = y_train[train_idx]
			X_val_fold = X_train[val_idx]
			y_val_fold = y_train[val_idx]
			knn = KNN(n_neighbors=k)
			knn.train(X_tr, y_tr)

			y_tr_pred = knn.predict(X_tr)
			tr_acc = accuracy_score(y_tr, y_tr_pred)
			fold_train_accs.append(tr_acc)

			y_val_pred = knn.predict(X_val_fold)
			v_acc = accuracy_score(y_val_fold, y_val_pred)
			fold_val_accs.append(v_acc)

		fold_train_accs = np.array(fold_train_accs)
		fold_val_accs = np.array(fold_val_accs)

		mean_train_accs.append(fold_train_accs.mean())
		std_train_accs.append(fold_train_accs.std())
		mean_val_accs.append(fold_val_accs.mean())
		std_val_accs.append(fold_val_accs.std())

	mean_train_accs = np.array(mean_train_accs)
	std_train_accs = np.array(std_train_accs)
	mean_val_accs = np.array(mean_val_accs)
	std_val_accs = np.array(std_val_accs)

	# figure
	fig, ax = plt.subplots()

	ax.plot(ks, mean_train_accs, label='CV Mean Training Accuracy')
	ax.fill_between(ks, mean_train_accs - std_train_accs, mean_train_accs + std_train_accs, alpha=0.2)
	ax.plot(ks, mean_val_accs, label='CV Mean Validation Accuracy')
	ax.fill_between(ks, mean_val_accs - std_val_accs, mean_val_accs + std_val_accs, alpha=0.2)
	ax.set_xlabel('n_neighbors (k)')
	ax.set_ylabel('Accuracy')
	ax.set_title(f'Part 2c - {n_folds}-fold Cross-Validation Hyperparameter Tuning')
	ax.legend()
	fig.savefig(join(plots_directory, f'part2c_hyperparemeter_tuning_k_fold.png'))
	plt.close(fig)

	max_mean_val = np.max(mean_val_accs)
	candidate_idxs = np.where(mean_val_accs == max_mean_val)[0]
	opt_idx = candidate_idxs[-1]
	optimal_n_neighbors = int(ks[opt_idx])
	training_accuracy = mean_train_accs[opt_idx]
	validation_accuracy = mean_val_accs[opt_idx]

	knn_opt = KNN(n_neighbors=optimal_n_neighbors)
	knn_opt.train(X_train, y_train)
	testing_accuracy = accuracy_score(y_test, knn_opt.predict(X_test))

	fig = plot_decision_boundary(X_train, y_train, knn_opt, title=f'Part 2c - Decision Boundary (K={optimal_n_neighbors})')
	fig.savefig(join(plots_directory, f'part2c_decision_boundary_training.png'))


	print(f'Part 2c - Optimal n_neighbors wth k-fold: {optimal_n_neighbors}')
	print(f'Part 2c - CV mean training accuracy: {np.round(training_accuracy,3)}')
	print(f'Part 2c - CV mean Validation accuracy: {np.round(validation_accuracy,3)}')

	print(f'Part 2c - Testing Accuracy (K={optimal_n_neighbors}): {np.round(testing_accuracy,3)}')

	

def part3a():

	"""
	Create a figure showing the entire imbalanced dataset and print the frequency of each label

	"""

	# figure
	fig, ax = plt.subplots()

	# load imbalanced dataset
	X, y = load_imbalanced_dataset()

	fig, ax = plot_dataset(X, y, title='Part 3a - Imbalanced Dataset')
    
	total = len(y)
	count0 = int(np.sum(y == 0))
	count1 = int(np.sum(y == 1))
    
	proportion_class_0 = count0 / total if total > 0 else 0.0
	proportion_class_1 = count1 / total if total > 0 else 0.0


	# create figures and save
	fig.savefig(join(plots_directory, 'part3a_imbalanced_dataset.png'))

	print(f'Part 3a - Proportion Class 0: {np.round(proportion_class_0, 3)}')
	print(f'Part 3a - Proportion Class 1: {np.round(proportion_class_1, 3)}')


def part3b(n_neighbors=8):

	"""
	Train a knn model on the imbalanced dataset with k=8. mbalanced dataset. Print to the console and 
	report the accuracy, precision, recall, and f1 score that your model achieves on the imbalanced dataset. 
	Create a decision boundary figure for the model overlayed on the dataset. 

	"""

	# load imbalanced
	X, y = load_imbalanced_dataset()

	knn = KNN(n_neighbors=n_neighbors)
	knn.train(X, y)

	y_pred = knn.predict(X)

	# comppute metrics
	accuracy = accuracy_score(y, y_pred)
	precision = precision_score(y, y_pred)
	recall = recall_score(y, y_pred)
	f1 = f1_score(y, y_pred)


	# save figure and print metrics
	print(f'Part 3b - Accuracy: {np.round(accuracy,3)}')
	print(f'Part 3b - Precision: {np.round(precision,3)}')
	print(f'Part 3b - Recall: {np.round(recall,3)}')
	print(f'Part 3b - F1: {np.round(f1,3)}')
	fig = plot_decision_boundary(X, y, knn, title=f'Part 3b - Decision Boundary (K={n_neighbors})')
	fig.savefig(join(plots_directory, 'part3b.png'))



if __name__ == '__main__':

	part1()
	part2a()
	part2b()
	part2c()
	part3a()
	part3b()

	

