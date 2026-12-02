from ulab import numpy as np # type: ignore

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

def present(num):
    num = num[0]
    sign = -1 if num < 0 else 1
    return int("".join(
        [char for char in str(num) if char not in("0", ".", "-")][:2]
        )) * sign

def forward(x, verbose = False):
    out = np.dot(x, w1)+ b1
    if verbose:
        print(f"Neuron 1 Output: {present(out[:, 0])}\n"
            f"Neuron 2 Output: {present(out[:, 1])}\n"
            f"Pseudo-parameter 1: {present(pseudos_1[:, 0])}\n"
            f"Pseudo-parameter 2: {present(pseudos_1[:, 1])}")
    out = relu(out)
    out = pseudos_1 * out
    out = np.dot(out, w2) + b2
    if verbose:
        print(f"Neuron 3 Output: {present(out[:, 0])}\n"
            f"Neuron 4 Output: {present(out[:, 1])}\n"
            f"Pseudo-parameter 3: {present(pseudos_2[:, 0])}\n"
            f"Pseudo-parameter 4: {present(pseudos_2[:, 1])}")
    out = relu(out)
    out = pseudos_2 * out
    out = np.dot(out, w_out) + b_out
    if verbose: print(f"Final Output: {out}")
    return out

def backpropogate( 
             W1: np.ndarray, b1: np.ndarray, 
             p1: np.ndarray,
             W2: np.ndarray, b2: np.ndarray,
             p2: np.ndarray,
             W3: np.ndarray, b3, 
             x: np.ndarray, y: np.ndarray,
             verbose = False):

    hidden_1 = np.dot(x, W1)
    hidden_1 = hidden_1 + b1
    hidden_1_relu = relu(hidden_1)
    pseudo_hidden_1 = hidden_1_relu * pseudos_1

    hidden_2 = np.dot(pseudo_hidden_1, W2) + b2
    hidden_2_relu = relu(hidden_2)
    pseudo_hidden_2 = hidden_2_relu * p2

    pred = np.dot(pseudo_hidden_2, W3) + b3

    delta3 = (2 / pred.size) * (pred - y) # grad w.r.t output

    dJ_dW3 = np.dot(pseudo_hidden_2.T, delta3)
    dJ_db3 = np.sum(delta3, axis = 0)

    delta_pseudo_2 = np.dot(delta3, W3.T)
    delta2 = delta_pseudo_2 * p2 * (hidden_2 > 0) # grad w.r.t 2nd layer output

    dJ_dp2 = np.sum(delta_pseudo_2 * hidden_2_relu, axis = 0, keepdims = True)

    dJ_dW2 = np.dot(pseudo_hidden_1.T, delta2)
    dJ_db2 = np.sum(delta2, axis = 0)

    delta_pseudo_1 = np.dot(delta2, W2.T)
    delta1 = delta_pseudo_1 *  p1* (hidden_1 > 0) # grad w.r.t 1st layer

    dJ_dp1 = np.sum(delta_pseudo_1 * hidden_1_relu, axis = 0, keepdims = True)

    dJ_dW1 = np.dot(x.T, delta1)
    dJ_db1 = np.sum(delta1, axis = 0)

    if verbose:
        print(f"Neuron 1 - Pseudo-parameter grad: {present(dJ_dp1[:, 0])}\n"
              f"Neuron 2 - Pseudo-parameter grad: {present(dJ_dp1[:, 1])}\n"
              f"Neuron 3 - Pseudo-parameter grad: {present(dJ_dp2[:, 0])}\n"
              f"Neuron 4 - Pseudo-parameter grad: {present(dJ_dp2[:, 1])}\n")

    return (dJ_dW1, dJ_db1,
            dJ_dW2, dJ_db2,
            dJ_dW3, dJ_db3,
            dJ_dp1, dJ_dp2)

x, y = get_data()

epochs = 750
lr = 0.1
pseudo_1_lr = 0.5
pseudo_2_lr = 0.75

rng = np.random.Generator(11)

w1 = he_init(4, (4, 2))
b1 = np.zeros((1, 2))
w2 = he_init(2, (2, 2))
b2 = np.zeros((1, 2))

w_out = he_init(2, (2, 1))
b_out = np.zeros((1, 1))

pseudos_1 = rng.uniform(low = 0.5, high = 2, size = (1, 2))
pseudos_2 = rng.uniform(low = 0.5, high = 2, size = (1, 2))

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

for epoch in range(epochs):
    w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad, pseudos_1_grad, pseudos_2_grad= \
        backpropogate(w1, b1, pseudos_1, w2, b2, pseudos_2, w_out, b_out, x_train, y_train)

    w1 -= w1_grad * lr
    b1 -= b1_grad * lr
    w2 -= w2_grad * lr
    b2 -= b2_grad * lr
    w_out -= w3_grad * lr
    b_out -= b3_grad * lr
    pseudos_1 -= pseudos_1_grad * pseudo_1_lr
    pseudos_2 -= pseudos_2_grad * pseudo_2_lr

    if epoch % 50 == 0:
        print("=" * 50)
        print(f"Epoch {epoch}")
        idx = int(rng.random(size = None) * 10)
        x_sample, y_sample = x_train[idx, :], y_train[idx, :]
        forward(x_sample, verbose = True)
        print("Loss: {}".format(mse(forward(x_train), y_train)))

    if epoch == 600: lr = 0.01

pred = forward(x_test)
print(f"Test MSE: {mse(pred, y_test)}")