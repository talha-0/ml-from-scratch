import numpy as np

class LogisticRegression:

	"""
	Object to represent a logistic regression model

	"""

	def __init__(self, max_iters=1000, alpha=.05):

		"""
		Constructor called when object is initialized.

		"""

		###################
		## DO NOT MODIFY ##
		###################


		# alpha is the learning rate
		# max_iters is the maximum number of passes that 
		# are allowed through the entire training dataset
		self.alpha = alpha
		self.max_iters = max_iters

		# parameters
		self.w = None
		self.b = None

		# stores training loss per each iteration (epoch)
		self.training_loss_per_epoch = []



	def sigmoid(self, x):

		"""
		sigmoid function

		Args:
		x (np array): numpy array

		Returns:
		sig (np array): numpy array of sigmoid function of all values in x

		"""


		x = np.asarray(x)
		pos_mask = x >= 0
		neg_mask = ~pos_mask

		sig = np.empty_like(x, dtype=float)

		sig[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
		exp_x = np.exp(x[neg_mask])
		sig[neg_mask]= exp_x / (1.0 + exp_x)

		if sig.shape == ():
			return float(sig)
		
		return sig

	def log_loss(self, y, y_hat, epsilon=1e-16):

		"""
		computes log loss

		Args:
		y (np array): truth
		y_hat (np array): prediction
		epsilon (float): epsilon for numerical stability because argument for log cannot be <= 0

		Returns:
		loss (np array): log loss

		"""

	
		# DO NOT MODIFY THIS LINE OR PLACE ANY LINES OF CODE ABOVE IT
		# clip y_hat between eps and 1-eps to for numerical stability
		y_hat = np.clip(y_hat, epsilon, 1 - epsilon)

		y_arr = np.asarray(y)
		y_hat_arr = np.asarray(y_hat)

		loss_per_example = -(y_arr * np.log(y_hat_arr) + (1 - y_arr) * np.log(1 - y_hat_arr))
		
		if loss_per_example.size == 1:
			return float(loss_per_example)

		return float(np.mean(loss_per_example))


	def train(self, X, y):

		"""
		Trains logistic regression using stochastic gradient descent. Follow the instructions below

		1) Initialize w to a numpy array of zeros with d elements, and initialize b to a scalar value of 0.
		2) Iterate self.max_iters times and for each iteration, iterate through each example in the training set
		3) For each sample
			- compute the pre-activation value z = wx + b
			- compute the activation as a = sigmoid(z)
			- compute the log loss
			- compute the gradients dL/dw and dL/db as shown in the lecture slides
			- update w and b using the gradient descent update rule
		4) After iterating through all examples in the dataset, compute the predictions for the entire training dataset.
		   and compute the average training loss for the iteration (epoch). If the epoch loss did not decrease, then break from the  
		   outer loop to complete training. If this is the case, also reset the weights and bias to their state
		   from the previous iteration that had a lower loss. Do not save the training loss for this final iteration
		   where the loss increased.
		5) Store w, b, and a list of the average training loss at each iteration.

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels
			alpha (float): learning rate
			max_iter (int): maximum number of iterations


	 	 """

		X = np.asarray(X, dtype=float)
		y = np.asarray(y, dtype=float)

		n, d = X.shape

		w = np.zeros(d, dtype=float)
		b = 0.0

		self.training_loss_per_epoch = []
		prev_epoch_loss = None

		prev_epoch_w = w.copy()
		prev_epoch_b = float(b)

		for epoch in range(self.max_iters):
			for i in range(n):
				x_i = X[i]
				y_i = y[i]

				z = np.dot(w, x_i) + b
				a = self.sigmoid(z)
				error = a - y_i           
				dw = error * x_i          
				db = error               

				w = w - self.alpha * dw
				b = b - self.alpha * db

			logits = X.dot(w) + b
			a_all = self.sigmoid(logits)
			epoch_loss = float(self.log_loss(y, a_all))


			if prev_epoch_loss is None:
				self.training_loss_per_epoch.append(epoch_loss)
				prev_epoch_loss = epoch_loss
				prev_epoch_w = w.copy()
				prev_epoch_b = float(b)
				continue

			if epoch_loss < prev_epoch_loss:
				self.training_loss_per_epoch.append(epoch_loss)
				prev_epoch_loss = epoch_loss
				prev_epoch_w = w.copy()
				prev_epoch_b = float(b)
			else:
				w = prev_epoch_w.copy()
				b = float(prev_epoch_b)
				break

		self.w = np.asarray(w, dtype=float)
		self.b = float(b)


	
	def predict(self, X, threshold=.5):

		"""
		Computes predictions for multiple instances using logistic regression. Follow the directions below.

		1) Compute the pre activatiom z = wx + b for each example (this should be done using matrix multiplication without a loop)
		2) Compute the activation probability a = sigmoid(z)
		3) If activation is greater than or equal to the threshold (use >=), then predict the 1 class. Otherwise predict the 0 class.


		Args:
			X (2D numpy array): A numpy array of size (n x d) where each row is an instance

		Returns:
			y_pred: 1d array of predicted labels

		"""

		z = np.dot(X, self.w) + self.b
		a = self.sigmoid(z)

		y_pred = (a >= threshold).astype(int)

		return y_pred

	def name(self):

		"""
		Name of model
	
		"""

		return 'Logistic Regression'


