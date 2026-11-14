from ulab import numpy as np #type: ignore
from esp_autograd import Spyder
import gc

"""
uses Spyder's autograd to make a regression network.
status: does not work, retrace's backward mechanism is
recursive, consuming far too much ram.

do not run, you will encounter a memory error by epoch 2.
"""

x = np.zeros((442, 10))
y = np.zeros((442, 1))

with open("diabetes.csv") as f:
    f.readline()

    for i, line in enumerate(f):
        row = line.strip().split(",")

        for j in range(10):
            x[i, j] = float(row[j])

        y[i, 0] = float(row[10])

gc.collect()

"""
structure
10 inputs
first layer: 2 neurons, weight matrix w1, bias vector b1
second layer: 2 neurons, weight matrix w2, bias vector b2
output neuron: weight vector w_out, bias b_out
mse loss
"""

x = Spyder(x)
y = Spyder(y)

epochs = 200
lr = 0.01

rng = np.random.Generator(11)

w1 = Spyder(rng.uniform(-0.05, 0.05, (10, 2)))
b1 = Spyder(rng.uniform(-0.05, 0.05, (1, 2)))
w2 = Spyder(rng.uniform(-0.05, 0.05, (2, 2)))
b2 = Spyder(rng.uniform(-0.05, 0.05, (1, 2)))

w_out = Spyder(rng.uniform(-0.05, 0.05, (2, 1)))
b_out = Spyder(rng.random())

def forward(x):
    out = x @ w1 + b1
    out = out.relu()

    out = out @ w2 + b2
    out = out.relu()

    out = out @ w_out + b_out
    return out

def mse(pred, y):
    return ((y - pred) ** 2).mean()

gc.collect()

print("Free:", gc.mem_free())
print("Allocated:", gc.mem_alloc())
    
for epoch in range(epochs):
    pred = forward(x)
    loss = mse(pred, y)
    loss.retrace()

    loss_value = loss.unstick()

    w1.data -= w1.grad * lr 
    b1.data -= b1.grad * lr 
    w2.data -= w2.grad * lr 
    b2.data -= b2.grad * lr 
    w_out.data -= w_out.grad * lr 
    b_out.data   -= b_out.grad * lr 

    if epoch % 25 == 0:
        print("Epoch {}".format(epoch))
        print("Most recent loss = {}".format(loss_value))

    del pred, loss
    gc.collect()

