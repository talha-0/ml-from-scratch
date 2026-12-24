import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib import colors
from os.path import join

"""
utility functions

"""

def euclidean_distance(X, x):

  """
  Calculates the euclidean distance metric between vector x and all examples
  in dataset X which is (n x d). Do not use any loops!. This can be accomplished
  in one line of code with vectorized operations.

  Args:
  X (2d np.array): 2d array of size (n x d)
  x (1d np.array): 1d array of feature values for one xample

  Returns:
  distances (1d np.array): 1d array of euclidean distances

  """

  distances = np.linalg.norm(
    X - x, axis=1
  )
  

  return distances


def accuracy_score(y_true, y_pred):

  """
  Calculates the accuracy score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  
  float: accuracy score

  """

  ########################
  #### DO NOT MODIFY #####
  ########################

  accuracy = np.mean(y_true == y_pred)

  return accuracy


def precision_score(y_true, y_pred):

  """
  Calculates the precision score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: precision score

  """
  
  tp = np.sum(
    (y_pred == 1) & (y_true == 1)
  )
  fp = np.sum(
    (y_pred == 1) & (y_true != 1)
  )
  denom = tp + fp
  if denom == 0.0:
        return 0.0

  return tp/denom


def recall_score(y_true, y_pred):

  """
  Calculates the recall score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: recall score

  """
  
  tp = np.sum(
    (y_pred == 1) & (y_true == 1)
  )
  fn = np.sum(
    (y_pred != 1) & (y_true == 1)
  )
  denom = tp + fn
  if denom == 0.0:
        return 0.0
  
  return tp/denom


def f1_score(y_true, y_pred):

  """
  Calculates the f1 score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: f1 score

  """

  p = precision_score(
    y_true, 
    y_pred
  )
  r = recall_score(
    y_true, 
    y_pred
  )
  
  denom = p + r
  
  if denom == 0.0:
        return 0.0
  
  return 2 * (p * r) / denom

###############################
#### DO NOT MODIFY BELOW ######
###############################


def load_random_dataset():

  """
  loads random dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X = np.load(join('..', 'datasets', 'X_random.npy'))
  y = np.load(join('..', 'datasets', 'y_random.npy'))

  return X, y


def load_circle_dataset():

  """
  loads circle dataset


  Returns:
  X_train (2d  np.array): An array of size (n x d) 
  y_train (1d np.array): The array of labels of size n
  X_val (2d  np.array): An array of size (n x d) 
  y_val (1d np.array): The array of labels of size n
  X_test (2d  np.array): An array of size (n x d) 
  y_test (1d np.array): The array of labels of size n

  """


  X_train = np.load(join('..', 'datasets', 'X_circle_train.npy'))
  y_train = np.load(join('..', 'datasets', 'y_circle_train.npy'))
  X_val = np.load(join('..', 'datasets', 'X_circle_val.npy'))
  y_val = np.load(join('..', 'datasets', 'y_circle_val.npy'))
  X_test = np.load(join('..', 'datasets', 'X_circle_test.npy'))
  y_test = np.load(join('..', 'datasets', 'y_circle_test.npy'))

  return X_train, y_train, X_val, y_val, X_test, y_test


def load_imbalanced_dataset():

  """
  loads random dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X = np.load(join('..', 'datasets', 'X_imbalanced.npy'))
  y = np.load(join('..', 'datasets', 'y_imbalanced.npy'))

  return X, y



def plot_decision_boundary(X, y, model, title, resolution=0.02):
   
  """
  Visualizes the decision boundary for a 2D classification problem.

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])
  - model: A trained classifier with a predict method
  - resolution: Resolution of the mesh grid (default is 0.02)
  """

  # create figure
  fig, ax = plt.subplots()

  # Define the mesh grid over the feature space
  x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
  y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
  xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution), np.arange(y_min, y_max, resolution))

  # Predict the class labels for each point in the mesh grid
  Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
  Z = Z.reshape(xx.shape)

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  # Plot the decision boundary
  ax.contourf(xx, yy, Z, alpha=0.75, cmap=cmap)

  # Plot the points in the dataset
  scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  # Add labels and title
  ax.set_xlabel('Feature 0')
  ax.set_ylabel('Feature 1')
  ax.set_title(title)

  # Generate class labels like "Class 0", "Class 1", ...
  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  # Create custom legend with the class labels
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  # Create the legend
  ax.legend(handles, class_labels, loc='best')

  return fig



def plot_dataset(X, y, title, xlabel='Feature 0', ylabel='Feature 1', legend=True):
   
  """
  Visualizes a dataset

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])

  """

  # create figure
  fig, ax = plt.subplots()

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  # Plot the points in the dataset
  scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  # Add labels and title
  ax.set_xlabel(xlabel)
  ax.set_ylabel(ylabel)
  ax.set_title(title)

  # Generate class labels like "Class 0", "Class 1", ...
  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  # Create custom legend with the class labels
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  # Create the legend
  ax.legend(handles, class_labels, loc='best')

  return fig, ax


