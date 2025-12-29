import numpy as np

# Example dataset
X = np.array([[1, 2],
              [2, 3],
              [4, 5]], dtype=float)  # shape (3,2)
y = np.array([5, 7, 11], dtype=float)  # shape (3,)

# Initial weights and bias
w = np.zeros(X.shape[1])  # shape (2,)
b = 0.0

alpha = 0.01
num_iters = 1000

def compute_cost(X, y, w, b):
    m = X.shape[0]
    y_hat = X.dot(w) + b
    cost = (1/(2*m)) * np.sum((y_hat - y)**2)
    return cost

def gradient_descent(X, y, w, b, alpha, num_iters):
    m = X.shape[0]
    for i in range(num_iters):
        y_hat = X.dot(w) + b
        error = y_hat - y
        
        dw = (1/m) * X.T.dot(error)
        db = (1/m) * np.sum(error)
        
        w -= alpha * dw
        b -= alpha * db
        
        if i % 100 == 0:
            print(f"Iteration {i}: Cost {compute_cost(X, y, w, b)}")
    
    return w, b

w, b = gradient_descent(X, y, w, b, alpha, num_iters)

print("Final weights:", w)
print("Final bias:", b)
print("Final cost:", compute_cost(X, y, w, b))
