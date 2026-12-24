from DecisionTree import DecisionTree
from utils import plot_decision_boundary, load_random_dataset, load_circle_dataset, plot_dataset
import matplotlib.pyplot as plt
import numpy as np
from os.path import join, dirname, abspath, exists
from os import mkdir

#######################
#### DO NOT MODIFY ####

plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)

########################
########################

def part1():

	"""
	Train a decision tree with unconstrained depth on the random
	dataset. Create a decision boundary plot and print the accuracy to the console.
	Save your plot to the plots folder.

	"""

	# load dataset
	X, y = load_random_dataset()

	# create empty figure
	fig = plt.figure()

	# instantiate accuracy
	accuracy = None


	dTree = DecisionTree()
	dTree.train(X, y)
	accuracy = dTree.accuracy_score(X, y)

	# save figure and print accuracy
	print('Part 1 Accuracy:', accuracy)
 
	fig = plot_decision_boundary(X, y, dTree, "Part 1")
	fig.savefig(join(plots_directory, 'part1.png'))


def part2():

	"""
	Train a decision tree with unconstrained depth on the circle training 
	dataset. Create decision boundary plots overlayed both over the training
	and validation datasets. Print to he console the accuracy scores for both the training
	and validation datasets.

	"""

	# load dataset
	X_train, y_train, X_val, y_val = load_circle_dataset()

	# Train on train set
	dTree = DecisionTree()
	dTree.train(X_train, y_train)
 
	# create empty figure
	fig_training, fig_validation = plot_decision_boundary(X_train, y_train, dTree, "Part 2 train"), \
     plot_decision_boundary(X_val, y_val, dTree, "Part 2 val")

	# instantiate accuracy
	training_accuracy, validation_accuracy = dTree.accuracy_score(X_train, y_train), \
    	dTree.accuracy_score(X_val, y_val)

	# save figure and print accuracy
	print('Part 2 Training Accuracy:', training_accuracy)
	print('Part 2 Validation Accuracy:', validation_accuracy)
	fig_training.savefig(join(plots_directory, 'part2_training.png'))
	fig_validation.savefig(join(plots_directory, 'part2_validation.png'))


def part3():

	"""
	Train a decision tree with max_depth=1 on the circle training 
	dataset. Create decision boundary plots overlayed both over the training
	and validation datasets. Print to the console the accuracy scores for both the training
	and validation datasets.

	"""

	# load dataset
	X_train, y_train, X_val, y_val = load_circle_dataset()

	# create empty figure
	fig_training, fig_validation = plt.figure(), plt.figure()

	# instantiate accuracy
	training_accuracy, validation_accuracy = None, None


	# TODO
	# Train on train set
	dTree = DecisionTree(max_depth=1)
	dTree.train(X_train, y_train)
 
	# create empty figure
	fig_training, fig_validation = plot_decision_boundary(X_train, y_train, dTree, "Part 3 train"), \
     plot_decision_boundary(X_val, y_val, dTree, "Part 3 val")

	# instantiate accuracy
	training_accuracy, validation_accuracy = dTree.accuracy_score(X_train, y_train), \
    	dTree.accuracy_score(X_val, y_val)

	# save figure and print accuracy
	print('Part 3 Training Accuracy:', training_accuracy)
	print('Part 3 Validation Accuracy:', validation_accuracy)
	fig_training.savefig(join(plots_directory, 'part3_training.png'))
	fig_validation.savefig(join(plots_directory, 'part3_validation.png'))




def part4():

	"""
	Create a hyperparameter tuning curve by training multiple decision tree models, varying
	the max_depth hyerparmeter from 1 to 20, and making line plots for both the training 
	and validation accuracies. Print to the console the optimal max depth.

	"""

	# load circle dataset
	X_train, y_train, X_val, y_val = load_circle_dataset()

	# instantiate figure
	fig, ax = plt.subplots()

	# initialize optimal depth
	optimal_max_depth = None

	# TODO
	dTrees = []
	train_accuracies = []
	val_accuracies = []
	for i in range(1, 21):
		dTrees.append(DecisionTree(max_depth=i))
		dTrees[i-1].train(X_train, y_train)
		train_accuracies.append(dTrees[i-1].accuracy_score(X_train, y_train))
		val_accuracies.append(dTrees[i-1].accuracy_score(X_val, y_val))
	
	optimal_max_depth = np.argmax(val_accuracies) + 1

	ax.plot(range(1, 21), train_accuracies, label='Training Accuracy', color='blue', marker='o')
	ax.plot(range(1, 21), val_accuracies, label='Validation Accuracy', color='red', marker='x')
	
	ax.set_xlabel('Max Depth')
	ax.set_ylabel('Accuracy')
	ax.set_title('Training and Validation Accuracy vs Max Depth')
	ax.legend()
 
	ax.set_xticks(range(1, 21)) 
	# print optimal max depth and save
	print('Part 4 Optimal Max Depth:', optimal_max_depth)
	fig.savefig(join(plots_directory, 'part4_hyperparemeter_tuning_plot.png'))
	
	

def part5():

	"""
	For the optimal max depth found from part 4, create decision boundary plots 
	overlayed both over the training and validation datasets. Print to the console
	the accuracy scores for both the training and validation datasets.
	
	"""

	# load circle dataset
	X_train, y_train, X_val, y_val = load_circle_dataset()

	# create empty figure
	fig_training, fig_validation = plt.figure(), plt.figure()

	# instantiate accuracy
	training_accuracy, validation_accuracy = None, None


	# TODO
	dTree = DecisionTree(max_depth=4)
	dTree.train(X_train, y_train)
	
	training_accuracy = dTree.accuracy_score(X_train, y_train)
	validation_accuracy = dTree.accuracy_score(X_val, y_val)
	
	fig_training = plot_decision_boundary(X_train, y_train, dTree, "Part 5 training")
	fig_validation = plot_decision_boundary(X_val, y_val, dTree, "Part 5 validation")

	# save figure and print accuracy
	print('Part 5 Training Accuracy:', training_accuracy)
	print('Part 5 Validation Accuracy:', validation_accuracy)
	fig_training.savefig(join(plots_directory, 'part5_training.png'))
	fig_validation.savefig(join(plots_directory, 'part5_validation.png'))
	


if __name__ == '__main__':

	part1()
	part2()
	part3()
	part4()
	part5()

