# Modulino Buzzer brick

The Modulino Buzzer brick lets your app use a Modulino Buzzer (buzzer) connected to the Qwiic connector of the board or to a port of a Modulino Hub. The I2C communication runs on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoBuzzer`.

## Usage

`ModulinoBuzzer` plays a tone with `play_tone(frequency, duration_ms)` and stops it with `stop_tone()`:

```python
from arduino.app_bricks.modulino_buzzer import ModulinoBuzzer

buzzer = ModulinoBuzzer()   # autoscan for the address

buzzer.play_tone(440, 500)   # 440 Hz for 500 ms
buzzer.stop_tone()           # stop the current tone
```

`frequency` (Hz) and `duration_ms` must be non-negative integers: a wrong type raises `TypeError`, a negative value `ValueError`.

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The Modulino has a microcontroller of its own and is found on the bus by default (autoscan): pass `i2c_address` only if you changed the address of the module.

`i2c_address` is the first argument of the constructor: pass the hub port by name, `ModulinoBuzzer(hub_port=hub.port(0))` (see [Modulino Hub](#modulino-hub)).

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Modulino Hub

A Modulino Hub is an I2C multiplexer with 8 ports (0-7). It lets you use several Modulini that have the same I2C address, for example two Modulini Buzzer with the same address, by plugging them into different ports.

Create a `ModulinoHub` with its address, take a port with `port(n)` and pass it to the Modulino constructor as `hub_port`:

```python
from arduino.app_bricks.modulino_buzzer import ModulinoHub, ModulinoBuzzer

hub = ModulinoHub(0x70)

buzzer_a = ModulinoBuzzer(hub_port=hub.port(0))
buzzer_b = ModulinoBuzzer(hub_port=hub.port(3))
buzzer_c = ModulinoBuzzer()   # main bus, no hub
```

`ModulinoHub` doesn't use any resources and doesn't talk to the board by itself. The hub is set up on the board together with the first Modulino that uses one of its ports, and released when the last one is stopped.

### Rules and limitations

- **Hub address**: 0x70 by default. You can use up to 8 hubs on the same bus by setting the A0-A2 jumpers on the back of each hub (0x70-0x77). Each hub needs a different address.
- **Reserved addresses**: the addresses of the hubs you use are reserved, both on the main bus and behind the hub ports. Don't use them for other devices: a Modulino moved to the 0x70-0x77 range with the AddressChanger, or a third-party I2C device at one of those addresses, collides with the hub. The brick doesn't check for this.
- **Same port**: Modulini chained on the same port share that bus, so they need different addresses. Creating a second Modulino with the same address on the same port (or on the main bus) raises `ModulinoError`, and the first one keeps working.
- **No cascading**: a hub connected to the port of another hub is not supported. Connect every hub to the main bus.
