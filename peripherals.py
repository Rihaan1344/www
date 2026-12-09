from machine import Pin, ADC, PWM
import time 

class LED:
    def __init__(self, pin, pwm = False):
        self.pin = Pin(
            pin,
            mode = Pin.OUT,
        )
        self.pwm = pwm
        if pwm: self.pin = PWM(self.pin, freq = 1000)

    def out(self, value: int):
        if self.pwm:
            self.pin.duty_u16(value) # type: ignore
        else:
            if bool(value): self.pin.on() # type: ignore
            if not bool(value): self.pin.off() # type: ignore

    
class Button:
    def __init__(self, pin, debounce_ms = 50):

        """
        A button wrapper.
        Use .pressed for knowing if we have transitioned to pressed
        Use .released for knowing if we have transitioned to released.
        Use is_pressed to get the current button state
        Initialised with pull up resistor, but returns False -> not pressed, True -> pressed logic.

        """

        self.pin = Pin(pin, 
                       mode = Pin.IN,
                       pull = Pin.PULL_UP)

        self.debounce_ms = debounce_ms

        self.last_change = time.ticks_ms()

        self.last_raw = self.pin.value()
        self.stable_state = self.last_raw

        self.pressed = False
        self.released = False

    def update(self) -> None:
        """
        Update button states.
        Debounce logic:
            - Check if a change in state is detected.
            - If it is, set it to last_raw, last_change = curr_time.
            - Wait for debounce_ms
            - Change states
        """
        now = time.ticks_ms()
        raw = self.pin.value()

        self.pressed = False
        self.released = False
        
        if raw != self.last_raw:
            # first change detected - signal will now flicker before stabilising
            self.last_raw = raw
            self.last_change = now

        if time.ticks_diff(now, self.last_change) >= self.debounce_ms:
            # upd states
            if raw != self.stable_state:
                self.stable_state = raw # no need to upd last_raw as it wouldve been done in above if block

                if raw == 0: self.pressed = True
                else: self.released = True

    def is_pressed(self) -> bool:
        return self.stable_state == 0

class Potentiometer:
    def __init__(self, pin, tau = 0.2, atten = ADC.ATTN_11DB, def_min = -1, def_max = 1):

        """
        A Potentiometer wrapper.

        Attenuation defaults to ADC.ATTEN_11DB,
        Resolution defaults to ADC.WIDTH_12BIT(0 -> 4096, but normalised from 0 -> 65535)

        Uses an exponentially weighted average to smooth out values, i.e.,
            v_t = tau * x_t + (1 - tau) * v_t-1
        
        Compatible ADC pins on ESP32(not including ADC2, those conflict with wifi):

            • GPIO 32 (ADC1_CH4)
            • GPIO 33 (ADC1_CH5)
            • GPIO 34 (ADC1_CH6 — input-only, no internal pull-up/pull-down)
            • GPIO 35 (ADC1_CH7 — input-only, no internal pull-up/pull-down)
            • GPIO 36 / VP (ADC1_CH0 — input-only)
            • GPIO 39 / VN (ADC1_CH3 — input-only)
        
        """

        if not 0 <= tau <= 1: raise ValueError("Tau must be between 0 and 1")

        self.def_min = def_min
        self.def_max = def_max

        self.adc = ADC(Pin(pin), atten=atten)
        self.tau = tau

        self.value = 0
        self.initialised = False

    def update(self) -> None:

        """
        update value
        """

        raw = self.adc.read_u16()
        normalised = raw / 65535

        if not self.initialised:
            self.value = normalised
            self.initialised = True

        else:
            self.value = (
                self.tau * normalised + 
                (1 - self.tau) * self.value
            )

    def read(self) -> int | float:
        """
        returns most recent value mapped to default min and max. if you want the raw normalised reading, use pot.value
        """
        return self.map(self.def_min, self.def_max)

    def map(self, out_min: int | float, out_max: int | float) -> int | float:
        """
        map our value to some arbitrary min and max.
        only use if its a value different from your default(if min and max are defaults, use .read() instead)
        if you wish to access the normalised value, simply use pot.value instead.
        """
        return out_min + self.value * (out_max - out_min)

class InputPeripheralGroup:
    def __init__(self, *peripherals, read = lambda p: p.read(), **update_kwargs):
        """
        useful for maintaining lists of input peripherals.\n
        use the group.update() function to run the update() function on every peripheral\n
        use the read() function to perform the read() function on every peripheral.\n
        if read is not a method of that peripheral, you may pass a lambda which calls that method\n
        Eg, \n```button_group = Peripheral Group(btn1, btn2, ..., read = lambda btn: btn.is_pressed())\n```
        If the update function requires any arguments, you may pass it as an additional key word argument(**update_kwargs)
        """

        self.peripherals =  list(peripherals)
        self.update_kwargs = update_kwargs
        self.read_p = read

    def update(self):
        for peripheral in self.peripherals:
            peripheral.update(**self.update_kwargs)

    def read(self):
        outs = []
        for peripheral in self.peripherals:
            outs.append(self.read_p(peripheral))
        return outs

    def add(self, *peripherals):
        self.peripherals.extend(peripherals)

    def __getitem__(self, key):
        return self.peripherals[key]

class OutputPeripheralGroup:
    def __init__(self, *peripherals, out = lambda p, *args: p.out(*args)):
        """
        useful for maintaining lists of output peripherals.\n
        the .out() method by default calls the .out() method on all peripherals in the group.\n
        if a different function or lambda is passed in the out arguement during intialisation,
        then that function is called instead. \n
        when calling .out(), you may pass positional arguements to the .out() method for each peripheral.
        when doing so, ensure that the number of arguements you provide is equal to the number of peripherals
        in the group, else the code will silently fail. \n
        also ensure that the positional arguements for each peripheral is a list or tupple. \n
        for instance, \n
        ```leds = OutputPeripheralGroup(*[LED(pin, pwm = True) for pin in LED_PINS])
            leds.out([led1_intensity], 
                    [led2_intensity][,
                    ...])```
        
        """

        self.peripherals =  list(peripherals)
        self.out_p = out  

    def out(self, *args):
        """
        if args is provided, the number of args is expected to be the same as the number of peripherals.\n
        each arg is expected to be a tuple(to allow multiple positional args per peripheral)\n
        if args is not provided or is provided but unequal to the number of peripherals, the out method is called on each
        peripheral without passing any arguements.
        """
        if len(args) != len(self.peripherals):
            for peripheral in self.peripherals: self.out_p(peripheral) 
            return
        for peripheral, arg in zip(self.peripherals, args):
            self.out_p(peripheral, *arg)

    def add(self, *peripherals):
        self.peripherals.extend(peripherals)

    def __getitem__(self, key):
        return self.peripherals[key]