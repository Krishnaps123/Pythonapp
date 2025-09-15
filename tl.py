# train_iris_model.py
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import pickle
import os

# Load Iris dataset
iris = load_iris()
X = iris.data  # features
y = iris.target  # labels
target_names = iris.target_names  # class names

# Create and train the model
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Optionally save class names (so you can decode predictions later)
model.class_names = target_names

# Create a directory to save the model if it doesn't exist
os.makedirs("model", exist_ok=True)

# Save the model
with open("model/iris.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to model/iris.pkl")