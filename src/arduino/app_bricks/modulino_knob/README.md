# Modulino Knob brick

The Modulino Knob brick lets your app use a Modulino Knob (rotary encoder with button) connected to the Qwiic connector of the board or to a port of a Modulino Hub. The I2C communication, the polling of the inputs and the debounce run on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoKnob`.

## Usage

`ModulinoKnob` is a rotary encoder with a button. `set_on_change_callback(callback)` calls `callback(position, button, direction)` when the knob turns or the button changes:

- `position`: the encoder counter, which goes up turning one way and down turning the other way;
- `button`: 1 pressed, 0 released;
- `direction`: how much the position changed since the previous notification, positive or negative by the direction of the rotation (0 when only the button changed).

```python
from arduino.app_bricks.modulino_knob import ModulinoKnob

knob = ModulinoKnob()   # autoscan for the address

def on_knob(position, button, direction):
    if direction:
        print("turned", "up" if direction > 0 else "down", "to", position)
    if button:
        print("pressed")

knob.set_on_change_callback(on_knob)
knob.set_start_position(0)   # the counter starts from 0
```

The knob keeps its position across apps. `set_start_position(position)` sets the counter: the new position is notified with `direction` 0, as it is not a rotation. In the same way, the first notification after the Modulino starts doesn't count the position left by the previous app as a rotation. A change is notified when it has been stable for the debounce time, 30 ms by default: change it with `set_debounce(ms)`. `remove_on_change_callback()` stops the notifications.

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The Modulino has a microcontroller of its own and is found on the bus by default (autoscan): pass `i2c_address` only if you changed the address of the module.

`i2c_address` is the first argument of the constructor: pass the hub port by name, `ModulinoKnob(hub_port=hub.port(0))` (see [Modulino Hub](#modulino-hub)).

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Callbacks

Each Modulino with a callback has a thread of its own, started by `App.run()`, that calls it one notification at a time and in order. The notifications that arrive before `App.run()` wait, and are delivered when the app starts. The callback doesn't run on the main thread of your app: if it shares data with your loop, protect it (for example with a `threading.Lock`). While a callback runs, the notifications of its Modulino are queued, and if the callback is too slow the oldest are dropped (a warning is logged); the other Modulini are not delayed. An exception raised by the callback is logged and the next notifications still call it. Removing the callback, also from inside the callback, stops the calls right away: the queued notifications are dropped. Passing something that is not callable raises `TypeError`.

## Modulino Hub

A Modulino Hub is an I2C multiplexer with 8 ports (0-7). It lets you use several Modulini that have the same I2C address, for example two Modulini Knob with the same address, by plugging them into different ports.

Create a `ModulinoHub` with its address, take a port with `port(n)` and pass it to the Modulino constructor as `hub_port`:

```python
from arduino.app_bricks.modulino_knob import ModulinoHub, ModulinoKnob

hub = ModulinoHub(0x70)

knob_a = ModulinoKnob(hub_port=hub.port(0))
knob_b = ModulinoKnob(hub_port=hub.port(3))
knob_c = ModulinoKnob()   # main bus, no hub
```

`ModulinoHub` doesn't use any resources and doesn't talk to the board by itself. The hub is set up on the board together with the first Modulino that uses one of its ports, and released when the last one is stopped.

### Rules and limitations

- **Hub address**: 0x70 by default. You can use up to 8 hubs on the same bus by setting the A0-A2 jumpers on the back of each hub (0x70-0x77). Each hub needs a different address.
- **Reserved addresses**: the addresses of the hubs you use are reserved, both on the main bus and behind the hub ports. Don't use them for other devices: a Modulino moved to the 0x70-0x77 range with the AddressChanger, or a third-party I2C device at one of those addresses, collides with the hub. The brick doesn't check for this.
- **Same port**: Modulini chained on the same port share that bus, so they need different addresses. Creating a second Modulino with the same address on the same port (or on the main bus) raises `ModulinoError`, and the first one keeps working.
- **No cascading**: a hub connected to the port of another hub is not supported. Connect every hub to the main bus.
