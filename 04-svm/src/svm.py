from cvxopt import matrix, solvers
import numpy as np

# suppress progress messages 
solvers.options['show_progress'] = False

class SVM:

	"""
	Object to represent a support vector machine model

	"""


	def __init__(
		self, 
		formulation_type, 
		margin_type, 
		C=1, 
		kernel='linear', 
		degree=3, 
		gamma=1

	):

		"""
		Constructor called when object is initialized

		"""

		###################
		## DO NOT MODIFY ##
		###################

		# valid inputs
		if formulation_type not in ['primal', 'dual']:
			print('ERROR: formulation type must either be primal or dual')
			return
		if margin_type not in ['hard', 'soft']:
			print('ERROR: margin type must either be primal or dual')
			return
		if kernel not in ['linear', 'polynomial', 'rbf']:
			print('ERROR: kernel must either be linear, polynomial, or rbf')
			return

		# formulation type is either 'primal' or 'dual'
		self.formulation_type = formulation_type

		# margin type is either 'hard' or 'soft
		# if dual will always use soft margin in this assignment
		if self.formulation_type == 'dual':
			self.margin_type = 'soft'
		else:
			self.margin_type = margin_type

		# slack variable regularization hyperparameter
		self.C = C

		# kernel hyperparameters
		self.kernel = kernel
		self.degree = degree
		self.gamma = gamma

		# parameters
		self.w = None
		self.b = None

		# need to store alpha to make prediction for 
		# non linear kernels that cant compute w
		self.alphas = None

		# need to store X and y for predicion with
		# non lienar kernel
		self.X = None
		self.y = None

		# flag whether solution was found
		self.solution_found = False


	def train(self, X, y):

		"""
		Trains an SVM model. Stores the parameters found in class attributes

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels (-1/1)

		"""

		###################
		## DO NOT MODIFY ##
		###################

		# reset the parameters
		self.w = None
		self.b = None
		self.solution_found = False

		# extract training data size
		n, d = X.shape

		# call different train function based on formulation
		if self.formulation_type == 'primal':
			if self.margin_type == 'hard':
				P, q, G, h, A, b = self.train_primal_hard_margin(X, y)
			elif self.margin_type == 'soft':
				P, q, G, h, A, b = self.train_primal_soft_margin(X, y, C=self.C)
		elif self.formulation_type == 'dual':
			P, q, G, h, A, b = self.train_dual(X, y, C=self.C, kernel=self.kernel, degree=self.degree, gamma=self.gamma)


		# put try/except around solver so that if problem is infeasible
		# it wont cause an error (if not solvable parameters will be None)

		try:

			# convert to cvxopt matrix objects
			if P is not None:
				P = matrix(P.astype(np.float64))
			if q is not None:
				q = matrix(q.astype(np.float64))
			if G is not None:
				G = matrix(G.astype(np.float64))
			if h is not None:
				h = matrix(h.astype(np.float64))
			if A is not None:
				A = matrix(A.astype(np.float64))
			if b is not None:
				b = matrix(b.astype(np.float64))

			# if linear constrains are provided then pass them to the solver
			# otherwise just pas objective and inequality constraints
			if A is not None and b is not None:
				solution = solvers.qp(P, q, G, h, A, b)
			else:
				solution = solvers.qp(P, q, G, h)

			# extract parameters
			parameters =  np.array(solution['x']).flatten()

			# store params
			# round to 3 decimals
			if self.formulation_type == 'primal':
				self.w = parameters[:d]
				self.b = parameters[d]
			elif self.formulation_type == 'dual':
				alpha = np.array(parameters)
				eps = 1e-8
				
				# set small alpha to 0
				alpha[alpha < eps] = 0

				self.alphas= alpha
				self.X = X
				self.y = y

				if self.kernel == 'linear':
					# compute w
					self.w = np.sum((alpha * y)[:, None] * X, axis=0)

					# compute b
					sv = (alpha > eps) & (alpha < self.C - eps)

					self.b = 0.0
					if np.any(sv):
						self.b = np.mean(y[sv] - X[sv] @ self.w)
					else:
						sv = alpha > eps
						self.b = np.mean(y[sv] - X[sv] @ self.w)
				else:

					# non-linear kernel: w not explicitly computed
					self.w = None

					# compute kernel matrix for training data
					K = self.compute_kernel_matrix(X, X, self.kernel, self.degree, self.gamma)

					# find indices of support vectors
					sv = (alpha > eps) & (alpha < self.C - eps)

					# compute b using KKT condition:
					# b = y_i - Σ_j α_j y_j K(x_j, x_i), averaged over SVs
					if np.any(sv):
						b_vals = []
						for i in np.where(sv)[0]:
							s = np.sum(alpha * y * K[:, i])
							b_vals.append(y[i] - s)
						self.b = np.mean(b_vals)
					else:
						# fallback if no mid-range support vectors
						s = np.sum(alpha * y * K, axis=0)
						self.b = np.mean(y - s)

			# round w and b
			if self.w is not None:
				self.w  = np.round(self.w, 3)
			self.b = np.round(self.b, 3)

			# set solution found flag
			self.solution_found = True

		except Exception as e:
			print(f'Unable to find solution to optimization formulation: - {e}')
			self.solution_found = False
	
	

	def train_primal_hard_margin(self, X, y):

		"""
		Trains hard margin SVM with primal formualation. Follow the directions below.

		1) Extract the number of examples (n) and the number of dimensions (d) of the training data (X)
		2) Define the number of parameters that will be learned in the primal form of SVM with a hard margin.
		3) Define the matrix P for the quadratic terms in the objective. (Hint: np.fill_diagonal will be helpful)
		4) Define the vector q for the linear terms in the objective (Hint: are there any?)
		5) Define the inequality constraints matrix G and vector h (Hint: these are dependent on X and y)

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels (-1/1)

		Returns:
			P, q, G, h, A, b: numpy arrays 

		"""

		## TODO

		# extract shape of training data
		n, d = X.shape

		# define the number of parameters that will be learned
		num_params = d + 1

		# quadratic terms in objective
		P = np.zeros((num_params, num_params))
		np.fill_diagonal(P[:d, :d], 1.0)

		# linear terms in objective
		q = np.zeros(num_params)

		# inequality constraints
		G = np.zeros((n, num_params))
		h = np.zeros(n)
		for i in range(n):
			G[i, :d] = -y[i] * X[i]	
			G[i, d] = -y[i] * 1.0
			h[i] = -1.0

		# there are no equality constraints for the hard 
		# margin primal formulation so leave these as None
		A = None
		b = None


		return P, q, G, h, A, b



	def train_primal_soft_margin(self, X, y, C):

		"""	
		Trains soft margin SVM with primal formualation. Follow the directions below.

		1) Extract the number of examples (n) and the number of dimensions (d) of the training data (X)
		2) Define the number of parameters that will be learned in the primal form of SVM with a soft margin. 
		3) Define the matrix P for the quadratic terms in the objective. (Hint: np.fill_diagonal will be helpful)
		4) Define the vector q for the linear terms in the objective (Hint: you will need C for this)
		5) Define the inequality constraints matrix G and vector h (Hint: there will 2n inequalities)

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels (-1/1)
			C (float): slack regularization hyperparameter
		
		Returns:
			P, q, G, h, A, b: numpy arrays 

		"""

		## TODO

		# extract shape of training data
		n, d = X.shape

		# define the number of parameters that will be learned
		num_params = d + 1 + n

		# quadratic terms in objective
		P = np.zeros((num_params, num_params))
		np.fill_diagonal(P[:d, :d], 1.0)

		# linear terms in objective
		q = np.zeros(num_params)
		q[d + 1:] = C

		# inequality constraints
		G = np.zeros((2 * n, num_params))
		h = np.zeros(2 * n)
		for i in range(n):
			G[i, :d] = -y[i] * X[i]
			G[i, d] = -y[i] 
			G[i, d + 1 + i] = -1.0
			h[i] = -1.0

		for i in range(n):
			G[n + i, d + 1 + i] = -1.0
			h[n + i] = 0.0

		# there are no equality constraints for the soft margin 
		# primal formulation so leave these as None
		A = None
		b = None


		return P, q, G, h, A, b



	def train_dual(self, X, y, C, kernel, degree, gamma):

		"""	
		Trains soft margin SVM with dual formualation and kernels. Follow the directions below.

		1) Extract the number of examples (n) and the number of dimensions (d) of the training data (X)
		2) Define the number of parameters that will be learned in the dual form of SVM with a soft margin. 
		3) Define the matrix P for the quadratic terms in the objective. 
		(Hint: np.outer will be helpful and you will need to call the compute_kernel_matrix function)
		4) Define the vector q for the linear terms in the objective.
		5) Define the inequality constraints matrix G and vector h
		6) Define the equality constraints matrix A and vector b

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels (-1/1)
			C (float): slack regularization hyperparameter
			kernel (string): kernel type
			degree (int): degree for polynomial kernel
			gamma (float): kernel coefficient for polynomial and rbf kernel
		
		Returns:
			P, q, G, h, A, b: numpy arrays

		"""

		## TODO

		# extract shape of training data
		n, d = X.shape

		# define the number of parameters that will be learned
		num_params = n

		# compute kernel matrix K
		K = self.compute_kernel_matrix(X, X, kernel, degree, gamma)

		# quadratic terms in objective
		P = np.outer(y, y) * K
	
		# linear terms in objective
		q = -np.ones(n)
		
		# inequality constraints
		G = np.vstack((-np.eye(n), np.eye(n)))
		h = np.hstack((np.zeros(n), C * np.ones(n)))

		# equality constraints
		A = y.reshape(1, -1).astype(float)
		b = np.array([0.0])

		return P, q, G, h, A, b


	def compute_kernel_matrix(self, X1, X2, kernel, degree, gamma):

		"""
		Computes the kernel matrix for two matrices

		1) Compute the linear kernel (Hint: use @ for matrix multiplication)
		2) Compute the polynomial kernel (Hint: this will use gamma and degree)
		2) Compute the rbf kernel (Hint: rewrite the l2 norm and use broadcasting)

		Args:
			X1 (np array): n x d array 
			X2 (np array): n x d array 
			kernel (string): kernel type
			degree (int): degree for polynomial kernek
			gamma (float): kernel coefficient for polynoimal and rbf kernel
		
		Returns:
			K: nxn kernel matrix 

		"""

		## TODO

		if kernel == 'linear':
			K = X1 @ X2.T
		elif kernel == 'polynomial':
			# (gamma * <x, z> + 1)^degree
			K = (gamma * (X1 @ X2.T) + 1.0) ** degree
		elif kernel == 'rbf':
			X1_sq = np.sum(X1 ** 2, axis=1)[:, None]
			X2_sq = np.sum(X2 ** 2, axis=1)[None, :]
			sq_dists = X1_sq + X2_sq - 2.0 * (X1 @ X2.T)
			K = np.exp(-gamma * sq_dists)
		else:
			raise ValueError("Unknown kernel type")

		return K


	
	def predict(self, X):

		"""
		Computes predictions for SVM

		Args:
			X (2D numpy array): A numpy array of size (n x d) where each row is an instance

		Returns:
			y_pred: 1d array of predicted labels

		"""

		###################
		## DO NOT MODIFY ##
		###################

		if not self.solution_found:
			return None

		# compute prediction
		if self.formulation_type == 'primal' or self.kernel == 'linear':
			y_pred = self.w @ X.T + self.b
		else:
			# compute kernel matrix between training data and new data
			K = self.compute_kernel_matrix(self.X, X, kernel=self.kernel, degree=self.degree, gamma=self.gamma)
			y_pred = np.sum((self.alphas * self.y)[:, None] * K, axis=0) + self.b


		# get mask for positive class
		pos_class_mask = y_pred >= 0

		# get predeictions
		y_pred[pos_class_mask] = 1
		y_pred[~pos_class_mask] = -1
	

		return y_pred



	def name(self):

		"""
		Name of model
	
		"""

		return 'Support Vector Machine'


