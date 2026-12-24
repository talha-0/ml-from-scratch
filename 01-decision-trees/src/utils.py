import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib import colors
from os.path import join

"""
utility functions

"""

def entropy(S):

  """
  Calculates the entropy from an array of labels

  Args:
  S (1d np.array): An array of integers corresponding to class labels

  Returns:
  float: The entropy of the class label distribution

  """
  length = len(S)
  classes = {}
  entropy = 0

  for label in S:
    classes[label] = classes.get(label, 0) + 1

  for label in classes:
    prob = classes[label] / length
    entropy -= prob * math.log2(prob)

  return entropy



def information_gain(S, S1, S2):

  """
  Computes information gain for given parent labels and children labels

  Args:
  S (1d np.array): An array of integers corresponding to class labels of parent node
  S1 (1d np.array): An array of integers corresponding to class labels of one child node
  S2 (1d np.array): An array of integers corresponding to class labels of other child node

  Returns:
  float: information gain

  """

  return entropy(S) - len(S1) / len(S) * entropy(S1) - len(S2) / len(S) * entropy(S2)


def best_split_for_feature(x, y):

  """
  Finds the best split value for a given feature. The potential split values will be the midpoints
  between the ordered array of feature values. For example, if the unique feature values in x
  are [3, 9, 10, 12], the possible splits will be [>=6, >=9.5, >=11].
  For each potential split value you will need to compute the information gain, and then return
  the split value with the highest information gain, along with the information gain for that split value.
  If there are multiple split values with the maximum information gain, choose the smallest split value among them.

  Args:
  x (1d np.array): An array of size n for a specific feature across all training examples
  y (1d np.array): The array of labels of size n

  Returns:

  float: split value
  float: information gain

  """

  candidates = []

  for val in x:
    if val not in candidates:
      candidates.append(val)
  
  candidates.sort()

  best_split = None
  max_information_gain = 0

  for i in range(len(candidates)-1):
    split = (candidates[i] + candidates[i+1]) / 2
    info = information_gain(
      y,
      [y[j] for j in range(len(x)) if x[j] < split],
      [y[j] for j in range(len(x)) if x[j] >= split]
    )
    if info > max_information_gain or best_split is None:
      best_split = split
      max_information_gain = info

  return best_split, max_information_gain


def best_feature_to_split_on(X, y):

  """
  Finds the best feature to split on across all features. For each feature (column of X),
  you will need to find the best split value using the best_split_for_feature function
  that you implemented, and then choose the best feature to split on based on which has the
  highest information gain. If two features have the same information then choose the one
  with the samllest index.


  Args:
  X (2d np.array): A numpy array of size (n x d) 
  y (1d np.array): The array of labels of size n

  Returns:

  int: feature index to split on
  float: information gain
  float: value to split on

  """
  _, d = X.shape
  
  index = None
  max_in_gain = None
  best_split = None
  for i in range(d):
    col = X[:, i]
    split, in_gain = best_split_for_feature(col, y)

    if max_in_gain is None or in_gain > max_in_gain:
      index = i
      max_in_gain = in_gain
      best_split = split

  return index, max_in_gain, best_split



###############################
#### DO NOT MODIFY BELOW ######
###############################


def load_random_dataset():

  """
  loads random dataset

  Returns:
  X (2d np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X = np.load(join('..', 'datasets', 'X_random.npy'))
  y = np.load(join('..', 'datasets', 'y_random.npy'))

  return X, y


def load_circle_dataset():

  """
  loads circle dataset


  Returns:
  X_train (2d np.array): An array of size (n x d) 
  y_train (1d np.array): The array of labels of size n
  X_val (2d np.array): An array of size (n x d) 
  y_val (1d np.array): The array of labels of size n

  """


  X_train = np.load(join('..', 'datasets', 'X_circle_train.npy'))
  y_train = np.load(join('..', 'datasets', 'y_circle_train.npy'))
  X_val = np.load(join('..', 'datasets', 'X_circle_val.npy'))
  y_val = np.load(join('..', 'datasets', 'y_circle_val.npy'))

  return X_train, y_train, X_val, y_val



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

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  # Plot the points in the dataset
  scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  # Add labels and title
  plt.xlabel(xlabel)
  plt.ylabel(ylabel)
  plt.title(title)

  # Generate class labels like "Class 0", "Class 1", ...
  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  # Create custom legend with the class labels
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  # Create the legend
  plt.legend(handles, class_labels, loc='best')

  # Show the plot
  plt.show()


