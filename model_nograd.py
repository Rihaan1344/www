from ulab import numpy as np #type: ignore
import gc #type: ignore
"""
structure
10 inputs
first layer: 2 neurons, weight matrix w1, bias vector b1
relu
second layer: 2 neurons, weight matrix w2, bias vector b2
relu
output neuron: weight vector w_out, bias b_out
mse loss
"""

def get_data():
    x = np.zeros((500, 4))
    y = np.zeros((500, 1))

    with open("ccpp.csv") as f:
        f.readline()

        for i, line in enumerate(f):
            row = line.strip().split(",")

            for j in range(4):
                x[i, j] = float(row[j])
    
            y[i, 0] = float(row[4])
    return x, y

def standardize(x, mean, std):
    return (x - mean) / std

def he_init(fan_in, shape):
    limit = (6 / fan_in) ** 0.5
    return rng.uniform(-limit, limit, shape)

def mse(pred, y):
    return np.mean((y - pred) ** 2)

def relu(x):
    return np.maximum(0, x)

def forward(x):
    out = np.dot(x, w1)+ b1
    out = relu(out)
    out = np.dot(out, w2) + b2
    out = relu(out)
    out = np.dot(out, w_out) + b_out
    return out

def backpropogate( 
             W1: np.ndarray, b1: np.ndarray, 
             W2: np.ndarray, b2: np.ndarray,
             W3: np.ndarray, b3, 
             x: np.ndarray, y: np.ndarray):

    hidden_1 = np.dot(x, W1)
    hidden_1 = hidden_1 + b1
    hidden_1_relu = relu(hidden_1)

    hidden_2 = np.dot(hidden_1_relu, W2) + b2
    hidden_2_relu = relu(hidden_2)

    pred = np.dot(hidden_2_relu, W3) + b3

    delta3 = (2 / pred.size) * (pred - y) # grad w.r.t output

    dJ_dW3 = np.dot(hidden_2_relu.T, delta3)
    dJ_db3 = np.sum(delta3, axis = 0)

    delta2 = np.dot(delta3, W3.T) * (hidden_2 > 0) # grad w.r.t 2nd layer output

    dJ_dW2 = np.dot(hidden_1_relu.T, delta2)
    dJ_db2 = np.sum(delta2, axis = 0)

    delta1 = np.dot(delta2, W2.T) * (hidden_1 > 0) # grad w.r.t 1st layer

    dJ_dW1 = np.dot(x.T, delta1)
    dJ_db1 = np.sum(delta1, axis = 0)

    return (dJ_dW1, dJ_db1,
            dJ_dW2, dJ_db2,
            dJ_dW3, dJ_db3)

x, y = get_data()
gc.collect()

epochs = 750
lr = 0.1

rng = np.random.Generator(11)

w1 = he_init(4, (4, 2))
b1 = np.zeros((1, 2))
w2 = he_init(2, (2, 2))
b2 = np.zeros((1, 2))

w_out = he_init(2, (2, 1))
b_out = np.zeros((1, 1))

train_size = int(0.8 * x.shape[0])
x_train, y_train = x[:train_size], y[:train_size]
x_test, y_test = x[train_size:], y[train_size:]

y_mean = np.mean(y_train)
y_std = np.std(y_train)

y_train = (y_train - y_mean) / y_std
y_test = (y_test - y_mean) / y_std

x_mean = np.mean(x_train, axis=0)
x_std = np.std(x_train, axis=0)

x_train = standardize(x_train, x_mean, x_std)
x_test = standardize(x_test, x_mean, x_std)

print(f"{x_train.shape=}, {x_test.shape=}, {y_train.shape=}, {y_test.shape=}")

for epoch in range(epochs):
    w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad = \
        backpropogate(w1, b1, w2, b2, w_out, b_out, x_train, y_train)

    w1 -= w1_grad * lr
    b1 -= b1_grad * lr
    w2 -= w2_grad * lr
    b2 -= b2_grad * lr
    w_out -= w3_grad * lr
    b_out -= b3_grad * lr

    if epoch % 50 == 0:
        print(f"Epoch {epoch}")
        print("Loss: {}".format(mse(forward(x_train), y_train)))
    if epoch == 600: lr = 0.01

    #if epoch == 250: lr = 0.0075

pred = forward(x_test)
print(f"Test MSE: {mse(pred, y_test)}")