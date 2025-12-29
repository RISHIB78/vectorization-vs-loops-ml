# ===============================
# Vectorization Project
# Linear Regression: Loop vs Vectorized
# ===============================

import numpy as np
import time

# -------------------------------
# 1. DATA GENERATION
# -------------------------------

np.random.seed(42)

m = 100000   # number of training examples
n = 10       # number of features

X = np.random.rand(m, n)
true_w = np.random.rand(n)
true_b = 5

y = X @ true_w + true_b   # ground truth labels

print("Data generated")
print("X shape:", X.shape)
print("y shape:", y.shape)


# -------------------------------
# 2. LOOP-BASED PREDICTION
# -------------------------------

def predict_loop(X, w, b):
    m, n = X.shape
    y_pred = np.zeros(m)

    for i in range(m):
        total = 0
        for j in range(n):
            total += w[j] * X[i][j]
        y_pred[i] = total + b

    return y_pred


# -------------------------------
# 3. VECTORIZED PREDICTION
# -------------------------------

def predict_vectorized(X, w, b):
    return X @ w + b


# -------------------------------
# 4. SPEED COMPARISON
# -------------------------------

print("\n--- Speed Comparison ---")

start = time.time()
y_loop = predict_loop(X, true_w, true_b)
loop_time = time.time() - start

start = time.time()
y_vec = predict_vectorized(X, true_w, true_b)
vec_time = time.time() - start

print(f"Loop time        : {loop_time:.4f} seconds")
print(f"Vectorized time  : {vec_time:.4f} seconds")
print(f"Speedup          : {loop_time / vec_time:.1f}x")


# -------------------------------
# 5. VECTORIZED GRADIENT DESCENT
# -------------------------------

def gradient_descent_vectorized(X, y, alpha=0.1, epochs=100):
    m, n = X.shape
    w = np.zeros(n)
    b = 0

    for _ in range(epochs):
        y_hat = X @ w + b
        error = y_hat - y

        dw = (1/m) * (X.T @ error)
        db = (1/m) * np.sum(error)

        w -= alpha * dw
        b -= alpha * db

    return w, b


print("\n--- Training with Vectorized Gradient Descent ---")

learned_w, learned_b = gradient_descent_vectorized(X, y)

print("True w (first 5):     ", true_w[:5])
print("Learned w (first 5):  ", learned_w[:5])
print("True b:              ", true_b)
print("Learned b:           ", learned_b)
