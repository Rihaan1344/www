from ulab import numpy as np # type: ignore
from machine import Pin, SPI, I2C
from peripherals import *
from max7219 import Matrix8x8
import neopixel
from i2c_lcd import I2cLcd
import time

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

def clear_all():
    lcd.clear()
    lcd.move_to(0, 0)
    matrix.fill(0)
    matrix.show()
    strip.fill((0, 0, 0))
    strip.write()
    leds.out()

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

clear_all()

matr_write(matrix, [0], ["1"])

lcd.putstr("working")