# Modulino Distance brick

The Modulino Distance brick lets your app use a Modulino Distance (time-of-flight distance sensor) connected to the Qwiic connector of the board or to a port of a Modulino Hub. The I2C communication, the polling of the inputs and the debounce run on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoDistance`.

## Usage

`ModulinoDistance` is a time-of-flight sensor at the fixed I2C address 0x29. `get_distance()` returns the last measure in millimeters, or NaN when it is not valid (for example nothing in range). Starting it waits up to 50 ms for the first measure, so the first `get_distance()` is already valid:

```python
from arduino.app_bricks.modulino_distance import ModulinoDistance

distance = ModulinoDistance()

print(distance.get_distance())
```

`set_threshold_callback(threshold_mm, callback, hysteresis_mm=20)` calls `callback(state, distance_mm)` only when the proximity state changes:

- `ModulinoDistance.NEAR`: the distance went below `threshold_mm`.
- `ModulinoDistance.FAR`: the distance went above `threshold_mm + hysteresis_mm`. An invalid measure (nothing in range) also counts as `FAR`.

`distance_mm` is -1 when the measure is not valid.

```python
def on_proximity(state, distance_mm):
    if state == ModulinoDistance.NEAR:
        motors.stop_motors()   # a ModulinoMotors of the app

distance.set_threshold_callback(150, on_proximity)   # NEAR below 15 cm, FAR again above 17 cm
```

The sensor measures every 20 ms. By default a new state is notified after the next measure confirms it: a single measure below `threshold_mm` followed by one at or above it does not raise `NEAR`. Calling `set_threshold_callback` again restarts from `FAR`, so an object already near is notified again. Use `set_debounce(ms)` to require a longer stable time. `remove_threshold_callback()` stops the notifications.

The notification goes from the board through the Linux side to your app, so it can arrive late or not at all if the app is busy or stuck. Don't use it as a safety-rated emergency stop.

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The I2C address is fixed, 0x29: it is the class constant `ModulinoDistance.I2C_ADDRESS`, and the constructor has no `i2c_address` argument.

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Callbacks

Each Modulino with a callback has a thread of its own, started by `App.run()`, that calls it one notification at a time and in order. The notifications that arrive before `App.run()` wait, and are delivered when the app starts. The callback doesn't run on the main thread of your app: if it shares data with your loop, protect it (for example with a `threading.Lock`). While a callback runs, the notifications of its Modulino are queued, and if the callback is too slow the oldest are dropped (a warning is logged); the other Modulini are not delayed. An exception raised by the callback is logged and the next notifications still call it. Removing the callback, also from inside the callback, stops the calls right away: the queued notifications are dropped. Passing something that is not callable raises `TypeError`.

## Modulino Hub

A Modulino Hub is an I2C multiplexer with 8 ports (0-7). It lets you use several Modulini that have the same I2C address, for example two Modulini Distance, whose address is fixed, by plugging them into different ports.

Create a `ModulinoHub` with its address, take a port with `port(n)` and pass it to the Modulino constructor as `hub_port`:

```python
from arduino.app_bricks.modulino_distance import ModulinoHub, ModulinoDistance

hub = ModulinoHub(0x70)

distance_a = ModulinoDistance(hub_port=hub.port(0))
distance_b = ModulinoDistance(hub_port=hub.port(3))
distance_c = ModulinoDistance()   # main bus, no hub
```

`ModulinoHub` doesn't use any resources and doesn't talk to the board by itself. The hub is set up on the board together with the first Modulino that uses one of its ports, and released when the last one is stopped.

### Rules and limitations

- **Hub address**: 0x70 by default. You can use up to 8 hubs on the same bus by setting the A0-A2 jumpers on the back of each hub (0x70-0x77). Each hub needs a different address.
- **Reserved addresses**: the addresses of the hubs you use are reserved, both on the main bus and behind the hub ports. Don't use them for other devices: a Modulino moved to the 0x70-0x77 range with the AddressChanger, or a third-party I2C device at one of those addresses, collides with the hub. The brick doesn't check for this.
- **Same port**: Modulini chained on the same port share that bus, so they need different addresses. Creating a second Modulino with the same address on the same port (or on the main bus) raises `ModulinoError`, and the first one keeps working.
- **No cascading**: a hub connected to the port of another hub is not supported. Connect every hub to the main bus.
