from utils import euclidean_distance
import statistics
import numpy as np


class KNN:

	"""
	Object to represent a k-nearest neighbors model
	

	"""

	def __init__(self, n_neighbors):

		"""
		Constructor called when object is initialized. Only need
		to store n_neighbors hyperparemeter. Initialize X_train and y_train to none

		"""

		###################
		## DO NOT MODIFY ##
		###################

		# store hyperparameters
		self.n_neighbors = n_neighbors

		# training dataset
		self.X_train = None
		self.y_train = None


	def train(self, X, y):

		"""
		trains a knn

		- does nothing but stores the the training dataset

		"""

		###################
		## DO NOT MODIFY ##
		###################

		self.X_train = X
		self.y_train = y



	def predict(self, X):

		"""
		computes predictions for multiple instances by iterating through
		each example and computing its prediction


		Args:
			X (2D numpy array): A numpy array of size (n x d) where each row a training instance

		Returns:
			y_pred: 1d array of predicted labels

		"""


		###################
		## DO NOT MODIFY ##
		###################

		# list to store predictions
		y_pred = []

		# iterate through all examples
		for x in X:

			# compute prediction for one example
			pred = self._predict(x)

			# append prediction to list
			y_pred.append(pred)


		return np.array(y_pred)


	def _predict(self, x):

		"""
		Computes k-nearest neightbors prediction for one example. Follow the instructions below.

		1) Compute the euclidean distance between x and the training dataset
		   using your euclidean distance function
		2) Find the n_neighbors smallest distances and get those examples
		   associated labels
		3) Find the mode of those labels. If there is a tie then choose the label 
		   with the lowest value
		4) return the label as the prediction


		Args:
			x (1d numpy array): 1d numpy array of features for one example to predict

		Returns:
			prediction: integer label that is the prediction

		"""

		distances = euclidean_distance(self.X_train, x)
		k = min(self.n_neighbors, len(self.y_train))
		nn_idx = np.argsort(distances)[:k]
		nn_labels = self.y_train[nn_idx]

		counts = np.bincount(nn_labels.astype(int))
		prediction = int(np.argmax(counts))

		return prediction


