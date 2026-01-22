#Matthew Allums and JonJon Kinley
#AIT-204: Deep Learning
#Professor Isac Artzi
#Due 1/18/26

#Linear Regression and Differentiation Essentials

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import streamlit as st

# Streamlit page setup
st.set_page_config(page_title="Linear Regression Demo", layout="wide")
st.title("Linear Regression and Gradient Descent Visualization")
st.markdown("""
This Streamlit app allows you to interactively explore linear regression training,
forward pass predictions, gradient descent, and loss evolution.
""")

# Sidebar for hyperparameters
st.sidebar.header("Hyperparameters")
learning_rate = st.sidebar.number_input("Learning Rate", value=0.001, step=0.0001, format="%.5f")
epochs = st.sidebar.number_input("Epochs", value=100, step=10)
batch_size = st.sidebar.number_input("Mini-Batch Size", value=16, step=1)
gd_method = st.sidebar.selectbox("Gradient Descent Method", ["batch", "mini-batch", "stochastic"])

"""
--------------------------------------------
        1. Data Generation and Split
--------------------------------------------
"""

#Read in synthetic data to a dataframe
df = pd.read_csv("linRegDataset.csv")

#Dividing dataset into training and testing data randomly to avoid bias
X = df.loc[:, ['x']]
y = df.loc[:, ['y']]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, train_size = .8)

X_train_np = X_train.values.flatten()
X_test_np = X_test.values.flatten()
y_train_np = y_train.values.flatten()
y_test_np = y_test.values.flatten()

# Display dataset and split
st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Training vs Testing Split")
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(X_train_np, y_train_np, color='blue', label='Training Data')
ax.scatter(X_test_np, y_test_np, color='red', label='Testing Data')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Training vs Testing Split')
ax.legend()
st.pyplot(fig)

"""
--------------------------------------------------------------
        2. Parameter Initialization and Forward Pass
--------------------------------------------------------------
"""

#Seed for reproducibility
np.random.seed(42)

#Randomly initializing bias and weight
b = np.random.uniform(-10, 10)  # bias (intercept)
w = np.random.uniform(-5, 5)    # weight (slope)

#Clear documentation of initial random bias and weight
st.write(f"Initialized bias (b): {b}")
st.write(f"Initialized weight (w): {w}")

#Use initialized parameters to generate initial predictions
x_vals = np.linspace(X.min().values[0], X.max().values[0], 100)
y_vals = b + w * x_vals

#Plot the data with the initial guesses superimposed on the dataset
st.subheader("Initial Model Guess")
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(X_train_np, y_train_np, color='blue', label='Training Data')
ax.scatter(X_test_np, y_test_np, color='red', label='Testing Data')
ax.plot(x_vals, y_vals, color='green', linestyle='--', label='Initial Model Guess')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Initial Linear Model Guess vs Data')
ax.legend()
st.pyplot(fig)

#Make Predictions Using the Model by Performing a Forward Pass:
def forward_pass(x, w, b):
    return w * x + b

outputTrain = forward_pass(X_train_np, w, b)
outputTest = forward_pass(X_test_np, w, b)

#Training vs. Forward Pass
st.subheader("Forward Pass Predictions - Training")
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(X_train_np, y_train_np, color='blue', label='Training')
ax.scatter(X_train_np, outputTrain, color='red', label='Forward Pass')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Predicted vs Actual Values')
ax.legend()
st.pyplot(fig)

#Testing
st.subheader("Forward Pass Predictions - Testing")
fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(X_test_np, y_test_np, color='blue', label='Testing')
ax.scatter(X_test_np, outputTest, color='red', label='Forward Pass')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Predicted vs Actual Values')
ax.legend()
st.pyplot(fig)

#Compute the Errors Including the Loss:
train_errors = y_train_np - outputTrain
test_errors = y_test_np - outputTest

mseTrain = np.mean(train_errors ** 2)
mseTest = np.mean(test_errors ** 2)
st.write(f"Initial Training MSE: {mseTrain}")
st.write(f"Initial Testing MSE: {mseTest}")

#Begin training
n = len(X_train_np)

train_losses = []
test_losses = []

for epoch in range(epochs):

    # Forward pass
    y_pred_train = forward_pass(X_train_np, w, b)
    y_pred_test = forward_pass(X_test_np, w, b)

    # Compute loss
    train_loss = np.mean((y_train_np - y_pred_train) ** 2)
    test_loss = np.mean((y_test_np - y_pred_test) ** 2)

    train_losses.append(train_loss)
    test_losses.append(test_loss)

    # Gradients
    dw = (-2/n) * np.sum(X_train_np * (y_train_np - y_pred_train))
    db = (-2/n) * np.sum(y_train_np - y_pred_train)

    # Parameter update
    w -= learning_rate * dw
    b -= learning_rate * db

st.subheader("Training vs Testing Loss Over Epochs")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(train_losses, label='Training Loss')
ax.plot(test_losses, label='Testing Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('MSE Loss')
ax.set_title('Loss Over Training Iterations')
ax.legend()
st.pyplot(fig)

"""
---------------------------------------------------------------------
        3. Batch, Mini-Batch, and Stochastic Gradient Descent
           Loss Visualization and Comparison
---------------------------------------------------------------------
"""

def train_gd(method="batch", batch_size=1, epochs=100, lr=0.001):
    w_temp, b_temp = w, b
    losses = []

    X_data = X_train_np
    y_data = y_train_np
    n = len(X_data)

    for epoch in range(epochs):

        if method == "batch":
            y_pred = forward_pass(X_data, w_temp, b_temp)
            loss = np.mean((y_data - y_pred) ** 2)
            dw = (-2/n) * np.sum(X_data * (y_data - y_pred))
            db = (-2/n) * np.sum(y_data - y_pred)

            w_temp -= lr * dw
            b_temp -= lr * db
            losses.append(loss)

        elif method == "stochastic":
            idx = np.random.randint(0, n)
            x_i = X_data[idx]
            y_i = y_data[idx]

            y_pred = forward_pass(x_i, w_temp, b_temp)
            loss = (y_i - y_pred) ** 2

            dw = -2 * x_i * (y_i - y_pred)
            db = -2 * (y_i - y_pred)

            w_temp -= lr * dw
            b_temp -= lr * db
            losses.append(loss)

        elif method == "mini-batch":
            indices = np.random.choice(n, batch_size, replace=False)
            x_batch = X_data[indices]
            y_batch = y_data[indices]

            y_pred = forward_pass(x_batch, w_temp, b_temp)
            loss = np.mean((y_batch - y_pred) ** 2)

            dw = (-2/len(x_batch)) * np.sum(x_batch * (y_batch - y_pred))
            db = (-2/len(x_batch)) * np.sum(y_batch - y_pred)

            w_temp -= lr * dw
            b_temp -= lr * db
            losses.append(loss)

    return losses

batch_losses = train_gd(method="batch")
mini_losses = train_gd(method="mini-batch", batch_size=16)
stochastic_losses = train_gd(method="stochastic")

st.subheader("Loss Comparison: Batch vs Mini-Batch vs Stochastic GD")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(batch_losses, label="Batch GD")
ax.plot(mini_losses, label="Mini-Batch GD")
ax.plot(stochastic_losses, label="Stochastic GD")
ax.set_xlabel("Iteration")
ax.set_ylabel("Loss (MSE)")
ax.set_title("Loss Comparison: Batch vs Mini-Batch vs Stochastic GD")
ax.legend()
st.pyplot(fig)

"""
---------------------------------------------------------------------
        4. Gradient as Partial Derivatives and Numerical Verification
---------------------------------------------------------------------
"""

def mse_loss(w, b, x, y):
    return np.mean((y - (w*x + b))**2)

epsilon = 1e-5

# Analytical gradients
dw_analytic = (-2/n) * np.sum(X_train_np * (y_train_np - forward_pass(X_train_np, w, b)))
db_analytic = (-2/n) * np.sum(y_train_np - forward_pass(X_train_np, w, b))

# Numerical gradients
dw_numeric = (mse_loss(w + epsilon, b, X_train_np, y_train_np) -
              mse_loss(w - epsilon, b, X_train_np, y_train_np)) / (2 * epsilon)

db_numeric = (mse_loss(w, b + epsilon, X_train_np, y_train_np) -
              mse_loss(w, b - epsilon, X_train_np, y_train_np)) / (2 * epsilon)

st.subheader("Gradient Verification")
st.write("Analytical dw:", dw_analytic, "Numerical dw:", dw_numeric)
st.write("Analytical db:", db_analytic, "Numerical db:", db_numeric)

"""
---------------------------------------------------------------------
        5. Gradient and Parameter Evolution Tracking
---------------------------------------------------------------------
"""

w_track, b_track = [], []
dw_track, db_track = [], []

w_temp, b_temp = w, b

for epoch in range(epochs):
    y_pred = forward_pass(X_train_np, w_temp, b_temp)

    dw = (-2/n) * np.sum(X_train_np * (y_train_np - y_pred))
    db = (-2/n) * np.sum(y_train_np - y_pred)

    w_temp -= learning_rate * dw
    b_temp -= learning_rate * db

    w_track.append(w_temp)
    b_track.append(b_temp)
    dw_track.append(dw)
    db_track.append(db)

st.subheader("Parameter Updates Over Time")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(w_track, label="w")
ax.plot(b_track, label="b")
ax.set_xlabel("Iteration")
ax.set_ylabel("Parameter Value")
ax.set_title("Model Parameter Updates Over Time")
ax.legend()
st.pyplot(fig)

st.subheader("Gradient Progression Over Time")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(dw_track, label="dw")
ax.plot(db_track, label="db")
ax.set_xlabel("Iteration")
ax.set_ylabel("Gradient Value")
ax.set_title("Gradient Progression Over Time")
ax.legend()
st.pyplot(fig)

"""
---------------------------------------------------------------------
        6. Large Gradients and Gradient Explosion Demonstration
---------------------------------------------------------------------
"""

large_lr = 0.1
w_explode, b_explode = w, b
explode_losses = []

for epoch in range(epochs):
    y_pred = forward_pass(X_train_np, w_explode, b_explode)
    loss = np.mean((y_train_np - y_pred) ** 2)
    explode_losses.append(loss)

    dw = (-2/n) * np.sum(X_train_np * (y_train_np - y_pred))
    db = (-2/n) * np.sum(y_train_np - y_pred)

    w_explode -= large_lr * dw
    b_explode -= large_lr * db

st.subheader("Training Instability Due to Large Gradients (Gradient Explosion)")
fig, ax = plt.subplots(figsize=(8,5))
ax.plot(explode_losses)
ax.set_xlabel("Iteration")
ax.set_ylabel("Loss")
ax.set_title("Gradient Explosion")
st.pyplot(fig)
