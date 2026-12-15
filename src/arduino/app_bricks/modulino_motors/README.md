# Modulino Motors brick

The Modulino Motors brick lets your app use a Modulino Motors (two DC motors or one stepper motor) connected to the Qwiic connector of the board or to a port of a Modulino Hub. The I2C communication, the polling of the inputs and the debounce run on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoMotors`.

## Usage

`ModulinoMotors` drives two DC motors (channels A and B) or one stepper motor. It starts in DC mode. `set_speed_a(percent)` and `set_speed_b(percent)` set one channel at a time, from -100 to 100 percent, and the sign gives the direction:

```python
from arduino.app_bricks.modulino_motors import ModulinoMotors

motors = ModulinoMotors()   # autoscan for the address

motors.set_speed_a(60)    # channel A forward at 60%
motors.set_speed_b(-30)   # channel B backwards at 30%, A keeps running
motors.stop_motors()      # stop both
```

For a stepper motor, enable the stepper mode and pass the full steps per revolution of your motor. `move(steps, rpm, release_ms=0, block=False)` moves by `steps` (negative to go backwards) at `rpm`:

```python
motors = ModulinoMotors(steps_per_revolution=200)

motors.set_stepper_mode(True)
motors.set_on_move_complete_callback(lambda: print("done"))
motors.move(400, 60)                # two revolutions at 60 rpm, returns right away
motors.move(-200, 30, block=True)   # one revolution backwards, waits for the end
motors.release()                    # free the shaft
```

With `release_ms=0` the motor keeps holding its position at the end of the move; 1 to 255 releases the coils that many milliseconds after the end. `hold()` and `release()` energize or release the coils right away. `set_half_step(True)` doubles the steps per revolution for a smoother movement. The stepper methods raise `RuntimeError` until `set_stepper_mode(True)` is called, and `set_speed_a`, `set_speed_b` and `stop_motors` raise it in stepper mode.

Both modes share the driver settings: `set_decay(mode)` with `DECAY_SLOW`, `DECAY_MIXED_SLOW`, `DECAY_MIXED_FAST` or `DECAY_FAST`, `set_half_full_scale(enabled)` for the 1.9 A range (better accuracy at low currents) instead of 3.8 A, and `set_frequency(hz)` for the DC PWM frequency (200 to 60000 Hz, 20000 by default). The configuration is cached: `is_stepper_mode()`, `is_half_step()`, `get_decay()`, `is_half_full_scale()` and `get_frequency()` return the values set (or the defaults read from the board when the Modulino starts) without reading the module, which is read again only after a failure or a mode change. `is_busy()` always reads the module. If the module is powered off or reconnected, call `stop()` and then `start()`. `get_current_a()` and `get_current_b()` return the current of each channel in milliamps.

The module starts in DC mode with the default settings. `stop()`, also when the app closes, stops the DC motors and, in stepper mode, releases the coils.

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The Modulino has a microcontroller of its own and is found on the bus by default (autoscan): pass `i2c_address` only if you changed the address of the module.

`i2c_address` is the first argument of the constructor: pass the hub port by name, `ModulinoMotors(hub_port=hub.port(0))` (see [Modulino Hub](#modulino-hub)).

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `RuntimeError` when a method can't be used in the current mode, for example `ModulinoMotors.hold()` in DC mode;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Callbacks

Each Modulino with a callback has a thread of its own, started by `App.run()`, that calls it one notification at a time and in order. The notifications that arrive before `App.run()` wait, and are delivered when the app starts. The callback doesn't run on the main thread of your app: if it shares data with your loop, protect it (for example with a `threading.Lock`). While a callback runs, the notifications of its Modulino are queued, and if the callback is too slow the oldest are dropped (a warning is logged); the other Modulini are not delayed. An exception raised by the callback is logged and the next notifications still call it. Removing the callback, also from inside the callback, stops the calls right away: the queued notifications are dropped. Passing something that is not callable raises `TypeError`.

## Modulino Hub

A Modulino Hub is an I2C multiplexer with 8 ports (0-7). It lets you use several Modulini that have the same I2C address, for example two Modulini Motors with the same address, by plugging them into different ports.

Create a `ModulinoHub` with its address, take a port with `port(n)` and pass it to the Modulino constructor as `hub_port`:

```python
from arduino.app_bricks.modulino_motors import ModulinoHub, ModulinoMotors

hub = ModulinoHub(0x70)

motors_a = ModulinoMotors(hub_port=hub.port(0))
motors_b = ModulinoMotors(hub_port=hub.port(3))
motors_c = ModulinoMotors()   # main bus, no hub
```

`ModulinoHub` doesn't use any resources and doesn't talk to the board by itself. The hub is set up on the board together with the first Modulino that uses one of its ports, and released when the last one is stopped.

### Rules and limitations

- **Hub address**: 0x70 by default. You can use up to 8 hubs on the same bus by setting the A0-A2 jumpers on the back of each hub (0x70-0x77). Each hub needs a different address.
- **Reserved addresses**: the addresses of the hubs you use are reserved, both on the main bus and behind the hub ports. Don't use them for other devices: a Modulino moved to the 0x70-0x77 range with the AddressChanger, or a third-party I2C device at one of those addresses, collides with the hub. The brick doesn't check for this.
- **Same port**: Modulini chained on the same port share that bus, so they need different addresses. Creating a second Modulino with the same address on the same port (or on the main bus) raises `ModulinoError`, and the first one keeps working.
- **No cascading**: a hub connected to the port of another hub is not supported. Connect every hub to the main bus.
