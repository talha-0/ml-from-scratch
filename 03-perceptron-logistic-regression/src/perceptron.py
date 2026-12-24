import numpy as np

class Perceptron:

		"""
		Object to represent a perceptron model

		"""

		def __init__(self, max_iters=1000):

			"""
			Constructor called when object is initialized.

			"""

			###################
			## DO NOT MODIFY ##
			###################

			# max_iters is the maximum number of passes that 
			# are allowed through the entire training dataset
			self.max_iters = max_iters

			# parameters
			self.w = None
			self.b = None

			# stores number of iterations training took to converge
			self.num_iterations = None



		def train(self, X, y):

			"""
			Trains perceptron model. Follow the instructions below

			1) Initialize w to a numpy array of zeros with d elements, and initialize b to a scalar value of 0
			2) Iterate self.max_iters times, and for each iteration, iterate through each example in the training set
			3) For each sample, compute the pre-activation value z = wx + b. If the prediction based on the pre-activation
			would be incorrect (e.g y_pred * z <= 0) then update the weights and bias based on the update rule from
			lecture (e.g. w = w + yx and b = b + y)
			4) If for any iteration all the training examples are predicted correctly, then break from the outer loop
			to complete the training
			5) Store w, b, and the number of iterations it took to train as class attributes

			Args:
				X (np array): n x d array of training data
				y (np array): array of training labels

		
			"""

			# initilaize w to a numpy array of zeros with d elements 
			w = np.zeros(X.shape[1])
			b = 0
			num_iterations = 0


			for it in range(self.max_iters):
				errors = 0
				for xi, yi in zip(X,y):
					z = np.dot(w,xi) + b
					if yi * z <= 0:
						w = w + yi * xi
						b = b + yi
						errors += 1
				
				if errors == 0:
					num_iterations = it + 1
					break
			
			else:
				num_iterations = self.max_iters


			# store w and b and number of iterations it took to converge
			self.w = w
			self.b = b
			self.num_iterations = num_iterations

			

		def predict(self, X):

			"""
			Computes predictions for multiple instances using perceptron. Follow the directions below.

			1) Compute z = wx + b for each example (this should be done using matrix multiplication without a loop)
			2) If the pre-activation (z) is >= 0 than predict the 1 class. If the pre-activation is < 0 then predict the -1 class.

			Args:
				X (2D numpy array): A numpy array of size (n x d) where each row is a training instance

			Returns:
				y_pred: 1d array of predicted labels

			"""

			z = np.dot(X, self.w) + self.b

			y_pred = np.where(z >= 0, 1, -1)

			return y_pred
		
		def name(self):

			"""
			Name of model
			"""
			return 'Perceptron'