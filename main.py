from ulab import numpy as np # type: ignore
from machine import Pin, SPI, I2C
from peripherals import *
from max7219 import Matrix8x8
import neopixel
from i2c_lcd import I2cLcd
import time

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

def present(num, digits = 2):
    num = float(num if not isinstance(num, np.ndarray) else num[0])
    if num == 0 : return 0
    return int("".join(
        [char for char in "{:.30f}".format(num) if char not in("0", ".", "-")][:digits]
        ))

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
    p2_val = present(p1[:, 1])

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
    pseudo_hidden_1 = hidden_1_relu * p1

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
            x_train: np.ndarray, y_train: np.ndarray,
            epochs: int = 100):

    for epoch in range(epochs):
        w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad, pseudos_1_grad, pseudos_2_grad= \
            backpropogate(
                W1, b1, p1,
                W2, b2, p2,
                W3, b3,
                x_train, y_train
            )

        W1 -= w1_grad * lr
        b1 -= b1_grad * lr
        W2 -= w2_grad * lr
        b2 -= b2_grad * lr
        W3 -= w3_grad * lr
        b3 -= b3_grad * lr
        p1 -= pseudos_1_grad * pseudo_1_lr
        p2 -= pseudos_2_grad * pseudo_2_lr

    w1_grad, b1_grad, w2_grad, b2_grad, w3_grad, b3_grad, pseudos_1_grad, pseudos_2_grad= \
            backpropogate(
                W1, b1, p1,
                W2, b2, p2,
                W3, b3,
                x_train, y_train
            )

    idx = int(rng.random(size = None) * x_train.shape[0])
    sample = x_train[idx:idx+1, :]

    res = forward(sample, W1, b1, p1, W2, b2, p2, W3, b3, fetch = True)

    res["n1"].append(present(pseudos_1_grad[:, 0], digits = 1))
    res["n2"].append(present(pseudos_1_grad[:, 1], digits = 1))
    res["n3"].append(present(pseudos_2_grad[:, 0], digits = 1))
    res["n4"].append(present(pseudos_2_grad[:, 1], digits = 1))

    return res

"""
structure
4 inputs
first layer: 2 neurons, weight matrix w1, bias vector b1
relu
pseudo parameter
second layer: 2 neurons, weight matrix w2, bias vector b2
relu
pseudo parameter
output neuron: weight vector w_out, bias b_out
mse loss
"""

x, y = get_data()

lr = 0.05
pseudo_1_lr = 0.25
pseudo_2_lr = 0.5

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

# ====================================
# Peripheral Pin and Object Definitions
# ====================================

# inits

STRIP_PIN = 27 #
NUM_LEDS = 60 # TODO: change after physically validating led strip
MATR_MOSI = 23 # din basically /
MATR_CS = 16 # chip select /    
MATR_SCK = 18 # like clock /
POT_PINS = [32, 33, 34, 35] 
BTN_PINS = [25, 26] #
LED_PINS = [13, 14, 17, 19] 
PROP_C = (0, 255, 0)
LCD_SCL = 22 #
LCD_SDA = 21 #

LED_ADDR = np.array([[1, 9], # inp -> hidden 1
                     [10, 29], # hidden 1 -> hidden 2
                     [30, 41]], dtype = np.uint8)  # hidden 2 -> out

strip = neopixel.NeoPixel(
    Pin(STRIP_PIN),
    NUM_LEDS
)

spi = SPI(
    1,
    sck = Pin(MATR_SCK),
    mosi = Pin(MATR_MOSI)
)

matrix = Matrix8x8(spi, Pin(MATR_CS), 16)

i2c = I2C(0,
          sda = LCD_SDA,
          scl = LCD_SCL)

lcd = I2cLcd(i2c,
             0x27,
             2, 
             16)

btns = InputPeripheralGroup(*[Button(p) for p in BTN_PINS], read = lambda btn: btn.is_pressed())
pots = InputPeripheralGroup(*[Potentiometer(p) for p in POT_PINS])
leds = OutputPeripheralGroup(*[LED(p, pwm = True) for p in LED_PINS], out = lambda p: p.out(0))

# functions

def map_vals(val, inp_min, inp_max, out_min, out_max):
    return ((out_max - out_min) / (inp_max - inp_min)) * (val - inp_min) + out_min

def check_activation(activation_no: int| None, flag = None):
    if activation_no is None: return None
    btns.update()
    return bool(flag) or btns[activation_no].is_pressed()

def propogate(starts: list, ends: list, wait_time: float = 0.05, activation: None | int = None) -> bool:
    """
    returns true if activation doesnt matter or activation was done
    returns false if not activated
    """

    activated = None if activation is None else False # flag to keep track of whether or not the player hit activation

    start = starts[0]
    end = ends[0]
    delta =(end - start) 
    step = 1 if delta >= 0 else -1

    for i in range(0, delta + step, step):
        strip.fill((0, 0, 0))

        for j in starts:
            strip[j + i] = PROP_C
            # normal prop
        activated = check_activation(activation, activated) # check if activation is done
        strip.write()
        time.sleep(wait_time)

    if activation is not None and not activated: return False # if the user wanted to check activation, and we have not activated
    
    return True # if the user doesnt care abt activation OR we have activated

def matr_write(global_matr: Matrix8x8, matr_nums: list, vals: list, clear = True, write = True) -> None:
    xs = [
    (global_matr.num - num - 1) * 8
    for num in matr_nums
    ]
    y = 0
    c = 1
    if clear:
        for x in xs:
            global_matr.fill_rect(x, 0, 16, 8, 0)

    for i in range(len(matr_nums)):
        global_matr.text(
            str(vals[i]),
            xs[i],
            y,
            c
        )
    if write: global_matr.show()

def animate_pairs(matrix: Matrix8x8, starts, values, delay = 0.04):

    for step in range(16):
        for x_start in starts:
            x = x_start + step
            matrix.fill_rect(x_start, 3, 16, 2, 0)
            matrix.pixel(x, 3, 1)
            matrix.pixel(x, 4, 1)
        matrix.show()
        time.sleep(delay)

    for start, val in zip(starts, values):
        matrix.fill_rect(start, 0, 16, 8, 0)
        matrix.text(str(val), start, 0, 1)

    matrix.show()

def animate_neurons(matrix: Matrix8x8, neuron_nos, outs, p_vals):
    starts = []
    values = []

    for neuron_no, out, weight in zip(neuron_nos, outs, p_vals):
        out_first = (neuron_no - 1) * 4 + 1
        weight_first = out_first + 2

        # Convert physical positions to logical X coordinates
        out_x = (matrix.num - out_first - 1) * 8
        weight_x = (matrix.num - weight_first - 1) * 8

        starts.extend([out_x, weight_x])
        values.extend([out, weight])

    animate_pairs(matrix, starts, values)

def clear_all():
    lcd.clear()
    lcd.move_to(0, 0)
    matrix.fill(0)
    matrix.show()
    strip.fill((0, 0, 0))
    strip.write()
    leds.out()

# neuron class(useful for backprop)

class Neuron:
    def __init__(self, out: int, pval: int, target: int, matr_start: int, global_matr: Matrix8x8, led: LED, pot: Potentiometer):
        self.out = out
        self.pval = pval
        self.target = target
        self.grad = target - pval

        self.intenisty = None

        self.global_matr = global_matr
        self.matr_start = matr_start
        self.led = led
        self.pot = pot

        self.pot.update()
        self.initial_reading = self.pot.value * 65535
        self.target_reading  = int(rng.random(size = None) * 65535) # the value which represents target, the one the player tries to achieve

        self.progress = 0
        
        led.out(0) # turn off led incase its left on from last epoch

    def update(self):
        self.pot.update()

        curr_reading = self.pot.map(0, 65535)

        distance = self.target_reading - self.initial_reading

        self.progress = (
            1.0 if distance == 0.0 else 
            (curr_reading - self.initial_reading) / distance
        )

        self.progress = max(0, min(1, self.progress))

        self.intensity = round(self.progress * 65535)

        self.led.out(self.intensity)

        new_val = self.pval + self.progress * self.grad

        matr_write(
            self.global_matr,
            [self.matr_start, self.matr_start + 2],
            [str(self.grad), str(present(new_val))],
            clear = False,
            write = False
        )

    def check_grad(self):
        return self.progress >= 0.9

    
# ====================================
# Final Workflow
# ====================================

def epoch(outs, pvals, targets):

    # intialise neurons

    neurons = []
    for i, params in enumerate(zip(outs, pvals, targets)):
        neurons.append(
            Neuron(*params, 4 * i + 1, matrix, leds[i], pots[i])
            )

    # -------------> Forward Pass <-------------

    clear_all()

    # first, propogate lights from inp -> hidden_1

    lcd.move_to(0, 0)
    lcd.putstr("Beginning")
    lcd.move_to(0, 1)
    lcd.putstr("Forward Pass...")

    propogate(starts = [LED_ADDR[0, 0]], ends = [LED_ADDR[0, 1]])

    # second, update first 8 matrices. 
    # first 2 -> n1 out
    # second 2 -> p1_val
    # third 2 -> n2_out
    # fourth 2 -> p1_val

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Calculating")
    lcd.move_to(0, 1)
    lcd.putstr("Outputs...")

    # animate the matrices
    animate_neurons(matrix, 
                    [1, 2],

                    [neurons[0].out, 
                     neurons[1].out],

                    [neurons[0].pval,
                     neurons[1].pval]
                )

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Outputs")
    lcd.move_to(0, 1)
    lcd.putstr("Calculated!")

    t = int(rng.random(size = None) * 7.5)

    time.sleep(t)

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Resuming")
    lcd.move_to(0, 1)
    lcd.putstr("Forward Pass...")

    # third, propogate again hidden_1 -> hidden_2 and check if activated
    game_continue = propogate(
        starts = [LED_ADDR[1, 0]],
        ends = [LED_ADDR[1, 1]],

        activation = 0
    )

    if not game_continue: return (False, "UhOh! Activation", "Failure :(")

    # fourth, update second 8 matrices. 
    # fifth 2 -> n3 out
    # sixth 2 -> p2_val
    # seventh 2 -> n4_out
    # eighth 2 -> p2_val

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Calculating")
    lcd.move_to(0, 1)
    lcd.putstr("Outputs...")

    animate_neurons(matrix, 
                    [3, 4],
                    
                    [neurons[2].out, 
                    neurons[3].out],

                    [neurons[2].pval,
                    neurons[3].pval]
                )

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Outputs")
    lcd.move_to(0, 1)
    lcd.putstr("Calculated!")

    t = max(2, int(rng.random(size = None) * 5.5))
    
    time.sleep(t)

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Resuming")
    lcd.move_to(0, 1)
    lcd.putstr("Forward Pass...")

    # fifth, propogate hidden_2 -> out
    
    game_continue = propogate(
        starts = [LED_ADDR[2, 0]],
        ends = [LED_ADDR[2, 1]],

        activation = 1
    )

    if not game_continue: return (False, "UhOh! Activation", "Failure :(")

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Forward Pass")
    lcd.move_to(0, 1)
    lcd.putstr("Complete!")

    # -------------> Backward Pass <-------------

    BACKWARD_TIME = 15_000

    # first, go completely back the network
    
    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Calculating")
    lcd.move_to(0, 1)
    lcd.putstr("Gradients...")

    propogate(
        [LED_ADDR[2, 1]],
        [LED_ADDR[2, 0]],
    )
    time.sleep(0.5)

    propogate(
        [LED_ADDR[1, 1]],
        [LED_ADDR[1, 0]],
    )
    time.sleep(0.5)

    propogate(
        [LED_ADDR[0, 1]],
        [LED_ADDR[0, 0]],
    )
    time.sleep(0.5)

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Calculated")
    lcd.move_to(0, 1)
    lcd.putstr("Gradients!")

    time.sleep(0.5)

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Awaiting update!")
    lcd.move_to(0, 1)
    lcd.putstr(f"Time left: 15s")

    start = time.ticks_ms()
    prev = -1

    while True:
        time.sleep_ms(10)

        matrix.fill(0)

        for n in neurons: n.update()

        matrix.show()

        elapsed = time.ticks_diff(time.ticks_ms(), start)
        remaining = max(0, (BACKWARD_TIME - elapsed) // 1000)

        if remaining != prev:
            lcd.move_to(11, 1)
            lcd.putstr("{:02d}".format(remaining))
            prev = remaining

        if elapsed >= BACKWARD_TIME:
            msg = "   Time's Up!   "
            break
        
        elif all([n.check_grad() for n in neurons]):
            msg = "Update Finished!"
            break
        
    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr(msg)

    time.sleep(0.5)

    if not all([n.check_grad() for n in neurons]): return (False, "Uh Oh! Weight", "Update Failure:(")

    lcd.clear()
    lcd.move_to(0, 0)
    lcd.putstr("Backward Pass")
    lcd.move_to(0, 1)
    lcd.putstr("Complete!")

    return (True, "Trained Network", "Successfully! :)")

# ====================================
# Game Loop
# ====================================

clear_all()

lcd.putstr("Initialising")
lcd.move_to(0, 1)
lcd.putstr("game...")

vals = [train(w1, b1, 
              pseudos_1, 
              w2, b2, 
              pseudos_2, 
              w_out, b_out,
              x_train, y_train
              ) for _ in range(6)
              ]

# vals -> six dicts, sixth unused

for i in range(6):

    if i == 5: continue

    inps = []

    for key in ["n1", "n2", "n3", "n4"]:

        n_vals = [] # per neuron values

        n_vals.append(vals[i][key][0]) # output of that neuron 
        n_vals.append(vals[i][key][1]) # pval of that neuron
        n_vals.append(vals[i + 1][key][1]) # pval of NEXT neuron[target of curr neuron]

        inps.append(n_vals)

    inps = np.array(inps)

    game_cont = epoch(*inps.T) # transpose it to get arr in the form [outs, pvals, targets] and unpack it

    if not game_cont[0]:
        clear_all()
        lcd.putstr(game_cont[1])
        lcd.move_to(0, 1)
        lcd.putstr(game_cont[2])
        break

else:
    clear_all()
    lcd.putstr(game_cont[1])
    lcd.move_to(0, 1)
    lcd.putstr(game_cont[2])