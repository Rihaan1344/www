from machine import Pin, SPI
from max7219 import Matrix8x8

spi = SPI(1, sck = Pin(14), mosi = Pin(13))

display = Matrix8x8(spi, Pin(27), 1)

display.brightness(3)

display.fill(0)
display.text("Hi", 0, 0, 1)
display.show()