from ulab import numpy as np # type: ignore
from machine import Pin, SPI
from peripherals import *
import neopixel
from max7219 import Matrix8x8
import time

"""
structure
10 inputs
first layer: 2 neurons, weight matrix w1, bias vector b1
relu
second layer: 2 neurons, weight matrix w2, bias vector b2
relu
output neuron: weight vector w_out, bias b_out
mse loss

workflow
"""

# ====================================
# Model Functions 
# ====================================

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

def forward(x,
            W1: np.ndarray, b1: np.ndarray, 
            p1: np.ndarray,
            W2: np.ndarray, b2: np.ndarray,
            p2: np.ndarray,
            W3: np.ndarray, b3,
            fetch = False,
            verbose = False):
    
    out = np.dot(x, W1)+ b1
    res = dict()

    n1_out = present(out[:, 0])
    n2_out = present(out[:, 1])
    p1_val = present(p1[:, 0])
    p2_val = present(p2[:, 1])

    if verbose:
        print(f"Neuron 1 Output: {n1_out}\n"
            f"Neuron 2 Output: {n2_out}\n"
            f"Pseudo-parameter 1: {p1_val}\n"
            f"Pseudo-parameter 2: {p2_val}")
        
    if fetch:
        res["n1"] = [n1_out, p1_val]
        res["n2"] = [n2_out, p2_val]

    out = relu(out)
    out = p1 * out
    out = np.dot(out, W2) + b2

    n3_out = present(out[:, 0])
    n4_out = present(out[:, 1])
    p3_val = present(p2[:, 0])
    p4_val = present(p2[:, 1])

    if verbose:
        print(f"Neuron 3 Output: {n3_out}\n"
            f"Neuron 4 Output: {n4_out}\n"
            f"Pseudo-parameter 3: {p3_val}\n"
            f"Pseudo-parameter 4: {p4_val}")

    if fetch:
            res["n3"] = [n3_out, p3_val]
            res["n4"] = [n4_out, p4_val]
        
    out = relu(out)
    out = p2 * out
    out = np.dot(out, W3) + b3
    
    if verbose: print(f"Final Output: {out}")
    res["out"] = out
    return res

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

def train(W1: np.ndarray, b1: np.ndarray, 
            p1: np.ndarray,
            W2: np.ndarray, b2: np.ndarray,
            p2: np.ndarray,
            W3: np.ndarray, b3, 
            x: np.ndarray, y: np.ndarray,
            epochs: int = 50):

    for epoch in range(epochs):
        w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad, pseudos_1_grad, pseudos_2_grad= \
            backpropogate(w1, b1, pseudos_1, w2, b2, pseudos_2, w_out, b_out, x_train, y_train)

        W1 -= w1_grad * lr
        b1 -= b1_grad * lr
        W2 -= w2_grad * lr
        b2 -= b2_grad * lr
        W3 -= w3_grad * lr
        b3 -= b3_grad * lr
        p1 -= pseudos_1_grad * pseudo_1_lr
        p2 -= pseudos_2_grad * pseudo_2_lr

    w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad, pseudos_1_grad, pseudos_2_grad= \
                backpropogate(w1, b1, pseudos_1, w2, b2, pseudos_2, w_out, b_out, x_train, y_train)

    idx = int(rng.random(size = None) * 10)
    sample = x_train[idx, :]

    res = forward(sample, W1, b1, p1, W2, b2, p2, W3, b3, fetch = True)

    res["n1"].append(pseudos_1_grad[:, 0])
    res["n2"].append(pseudos_1_grad[:, 1])
    res["n3"].append(pseudos_2_grad[:, 0])
    res["n4"].append(pseudos_2_grad[:, 1])

    return res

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

"""for epoch in range(epochs):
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
print(f"Test MSE: {mse(pred, y_test)}")"""

# ====================================
# Peripheral Pin and Object Definitions
# ====================================

# inits

STRIP_PIN = None
NUM_LEDS = None
MATR_DIN = None
MATR_CS = None
MATR_CLK = None
POT_PINS = []
BTN_PINS = []
PROP_C = (0, 255, 0)

LED_ADDR = np.array([(), (),  # inp -> n1, inp -> n2
            (), (),  # n1 -> n3,  n1 -> n4
            (), (), # n2 -> n4, n2 -> n3
            (), ()])  # n3 -> out, n4 -> out

strip = neopixel.NeoPixel(
    Pin(STRIP_PIN),
    NUM_LEDS
)

spi = SPI(
    1,
    sck = Pin(MATR_DIN),
    mosi = Pin(MATR_CLK)
)

matrix = Matrix8x8(spi, MATR_CS, 8)
btns = PeripheralGroup(*[Button(p) for p in BTN_PINS], read = lambda btn: btn.is_pressed())
pots = PeripheralGroup(*[Potentiometer(p) for p in POT_PINS])

# functions

def propogate(starts: list, ends: list, wait_time: float = 0.05) -> None:
    for i in range(ends[0] - starts[0]):
        for j in starts:
            strip.fill(0)
            strip[j + i] = PROP_C

        strip.write()
        time.sleep(wait_time)

def matr_write(global_matr: Matrix8x8, matr_nums: list, vals: list, clear = True) -> None:
    xs = [(num - 1) * 8 for num in matr_nums]
    y = 0
    c = 1
    if clear: global_matr.fill(0)
    for i in range(len(matr_nums)):
        global_matr.text(
            vals[i],
            xs[i],
            y,
            c
        )

# ==============================+=====
# Final Workflow
# ====================================

def epoch():
    # get display values
    vals = train(w1, b1, 
                 pseudos_1,
                 w2, b2,
                 pseudos_2,
                 w_out, b_out, 
                 x_train, y_train)

    # first, propogate lights from inp -> n1, inp -> n2 (LED_ADDR[0], LED_ADDR[1])
    first_starts = [LED_ADDR[0, 0], LED_ADDR[1, 0]]
    first_ends = [LED_ADDR[0, 1], LED_ADDR[1, 1]]

    propogate(starts = first_starts, ends = first_ends)

    # second, update first 8 matrices. 
    # first 2 -> n1 out
    # second 2 -> p1_val
    # third 2 -> n2_out
    # fourth 2 -> p1_val

    matr_write(matrix,
               matr_nums = [1, 3, 5, 7],
               vals = [
                   vals["n1"][0],
                   vals["n1"][1],
                   vals["n2"][0],
                   vals["n2"][1],
               ])

    # third, propogate again n1 -> n3, n1 ->n4, and n2 -> n3, n2 -> n4
    second_starts = [LED_ADDR[2, 0], LED_ADDR[3, 0], LED_ADDR[4, 0], LED_ADDR[5, 0]]
    second_ends = [LED_ADDR[2, 1], LED_ADDR[3, 1], LED_ADDR[4, 1], LED_ADDR[5, 1]]

    propogate(second_starts, second_ends)

    """
    LED_ADDR = np.array([(), (),  # inp -> n1, inp -> n2
            (), (),  # n1 -> n3,  n1 -> n4
            (), (), # n2 -> n4, n2 -> n3
            (), ()])  # n3 -> out, n4 -> out
    """

    # fourth, update second 8 matrices. 
    # fifth 2 -> n3 out
    # sixth 2 -> p2_val
    # seventh 2 -> n4_out
    # eighth 2 -> p2_val

    matr_write(matrix,
            matr_nums = [9, 11, 13, 15],
            vals = [
                vals["n3"][0],
                vals["n3"][1],
                vals["n4"][0],
                vals["n4"][1],
            ])

    # fifth, propogate n3 -> out, n4 -> out

    out_starts = [LED_ADDR[6, 0], LED_ADDR[7, 0]]
    out_ends = [LED_ADDR[6, 1], LED_ADDR[7, 1]]

    propogate(out_starts, out_ends)

    # sixth, 