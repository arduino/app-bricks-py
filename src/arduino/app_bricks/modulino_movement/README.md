# Modulino Movement brick

The Modulino Movement brick lets your app use a Modulino Movement (accelerometer and gyroscope) connected to the Qwiic connector of the board or to a port of a Modulino Hub. The I2C communication, the polling of the inputs and the debounce run on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoMovement`.

## Usage

`ModulinoMovement` measures the acceleration on 3 axes (in g) and the angular rate around them (in degrees per second). `get_sample()` takes a new measure and returns a `MovementSample`, a tuple `(x, y, z, roll, pitch, yaw)` that can also be read by field:

```python
from arduino.app_bricks.modulino_movement import ModulinoMovement, MovementSample

movement = ModulinoMovement()

sample = movement.get_sample()
print(sample.x, sample.y, sample.z)   # about (0, 0, 1) g when the module lies flat
x, y, z, roll, pitch, yaw = sample
```

To receive the samples at a regular interval, `start_sample(ms, callback)` calls `callback(sample)` with a `MovementSample` every `ms` milliseconds (at least 100), until `stop_sample()`. If the callback is slower than the interval, it gets the latest sample and the ones in between are skipped:

```python
def on_sample(sample: MovementSample):
    print(sample.roll, sample.pitch, sample.yaw)

movement.start_sample(200, on_sample)   # 5 samples per second
...
movement.stop_sample()
```

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The default I2C address is 0x6A: pass `i2c_address` only if you changed the address of the module.

`i2c_address` is the first argument of the constructor: pass the hub port by name, `ModulinoMovement(hub_port=hub.port(0))` (see [Modulino Hub](#modulino-hub)).

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Callbacks

Each Modulino with a callback has a thread of its own, started by `App.run()`, that calls it one notification at a time and in order. The notifications that arrive before `App.run()` wait, and are delivered when the app starts. The callback doesn't run on the main thread of your app: if it shares data with your loop, protect it (for example with a `threading.Lock`). While a callback runs, the notifications of its Modulino are queued, and if the callback is too slow the oldest are dropped (a warning is logged); the other Modulini are not delayed. An exception raised by the callback is logged and the next notifications still call it. Removing the callback, also from inside the callback, stops the calls right away: the queued notifications are dropped. Passing something that is not callable raises `TypeError`.

## Modulino Hub

A Modulino Hub is an I2C multiplexer with 8 ports (0-7). It lets you use several Modulini that have the same I2C address, for example two Modulini Movement with the same address, by plugging them into different ports.

Create a `ModulinoHub` with its address, take a port with `port(n)` and pass it to the Modulino constructor as `hub_port`:

```python
from arduino.app_bricks.modulino_movement import ModulinoHub, ModulinoMovement

hub = ModulinoHub(0x70)

movement_a = ModulinoMovement(hub_port=hub.port(0))
movement_b = ModulinoMovement(hub_port=hub.port(3))
movement_c = ModulinoMovement()   # main bus, no hub
```

`ModulinoHub` doesn't use any resources and doesn't talk to the board by itself. The hub is set up on the board together with the first Modulino that uses one of its ports, and released when the last one is stopped.

### Rules and limitations

- **Hub address**: 0x70 by default. You can use up to 8 hubs on the same bus by setting the A0-A2 jumpers on the back of each hub (0x70-0x77). Each hub needs a different address.
- **Reserved addresses**: the addresses of the hubs you use are reserved, both on the main bus and behind the hub ports. Don't use them for other devices: a Modulino moved to the 0x70-0x77 range with the AddressChanger, or a third-party I2C device at one of those addresses, collides with the hub. The brick doesn't check for this.
- **Same port**: Modulini chained on the same port share that bus, so they need different addresses. Creating a second Modulino with the same address on the same port (or on the main bus) raises `ModulinoError`, and the first one keeps working.
- **No cascading**: a hub connected to the port of another hub is not supported. Connect every hub to the main bus.
