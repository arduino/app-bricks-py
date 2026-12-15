# Modulino LED Matrix brick

The Modulino LED Matrix brick lets your app use a Modulino LED Matrix (12x8 LED matrix) connected to the Qwiic connector of the board. The I2C communication, the polling of the inputs and the debounce run on the microcontroller, through the `Arduino_ModulinoBridge` sketch library added by the brick; your Python app calls the methods of `ModulinoLEDMatrix`.

## Usage

`ModulinoLEDMatrix` shows 12x8 frames, the `Frame` objects of `arduino.app_utils` (the same ones used for the UNO Q LED matrix). `designer()` returns a `FrameDesigner` bound to the matrix size (`MODULINO_MATRIX`) and to the brightness levels of the current mode. `draw(frame)` shows a frame and `clear()` turns off every LED:

```python
from arduino.app_bricks.modulino_led_matrix import ModulinoLEDMatrix

matrix = ModulinoLEDMatrix()   # default address 0x39

designer = matrix.designer()
frame = designer.empty()
frame.set_value(3, 5, 1)       # row 3, column 5 on
matrix.draw(frame)
```

The matrix starts in monochrome mode: a pixel is on when its value is greater than 0, whatever the brightness levels of the frame. `set_grayscale(True)` switches to 16 brightness levels: the frame values are rescaled from the levels of the frame, so a frame designed with 8 levels (as in the LED Matrix Painter) is shown without conversions.

`play_animation(frames, loop=False)` plays an animation timed by the board, so it keeps a steady pace whatever your app is doing. `frames` is a list of `(frame, duration_ms)` items, the same taken by `sequence_to_c()`, up to `ModulinoLEDMatrix.MAX_FRAMES` (20):

```python
frames = [(frame_a, 200), (frame_b, 200), (frame_c, 400)]
matrix.play_animation(frames, loop=True)
...
matrix.stop_animation()   # the current frame stays on the matrix
```

The animation frames are shown on/off, also in grayscale mode. A new animation replaces the running one, and `draw()` or `clear()` stop it. Frames that are not 12x8 raise `ValueError`.

`on_animation_end_callback(callback)` calls `callback()` when an animation without loop ends, after the duration of its last frame. A stopped or replaced animation does not call it. To chain animations, play the next one from the callback:

```python
def on_end():
    matrix.play_animation(next_frames)
    matrix.remove_on_animation_end_callback()   # only once

matrix.on_animation_end_callback(on_end)
matrix.play_animation(frames)
```

## Starting and stopping

Create the Modulino at the top of your app. It is started when it is created, so its methods can be called right away, also before `App.run()`; `App.run()` stops it when the app closes. If the Modulino doesn't answer, the creation raises `ModulinoError`. `App.run()` calls `start()`, which does nothing on a Modulino already started, so the settings made before `App.run()` are kept.

`stop()` stops the notifications, turns the outputs off (motors, LEDs, sound and vibration; the Latch Relay keeps its position) and brings the settings back to the defaults. After `stop()`, `start()` initializes the Modulino again in its default state.

## Address

The default I2C address is 0x39: pass `i2c_address` only if you changed the address of the module.

## Errors

The methods raise:

- `TypeError` when an argument has the wrong type, for example `TypeError("frequency must be an integer, got float")`, and `ValueError` when it is out of range, for example `ValueError("power must be between 0 and 50, got 80")`;
- `ModulinoError` when the board can't do the operation, as `modulino <name>: cannot <operation>`, for example `modulino thermo_44: cannot get humidity`. If the call to the board failed (for example a timeout), the original exception is its `__cause__`.

`ModulinoError` is an `AppError` (`arduino.app_utils`): when it reaches the top of your app uncaught, the app prints a readable report, with a hint on how to fix the problem when there is one (for example, to check the cable of a Modulino that doesn't answer).

`Modulino` is the base class of the Modulino classes and is not exported: creating it directly raises `TypeError`.

## Callbacks

Each Modulino with a callback has a thread of its own, started by `App.run()`, that calls it one notification at a time and in order. The notifications that arrive before `App.run()` wait, and are delivered when the app starts. The callback doesn't run on the main thread of your app: if it shares data with your loop, protect it (for example with a `threading.Lock`). While a callback runs, the notifications of its Modulino are queued, and if the callback is too slow the oldest are dropped (a warning is logged); the other Modulini are not delayed. An exception raised by the callback is logged and the next notifications still call it. Removing the callback, also from inside the callback, stops the calls right away: the queued notifications are dropped. Passing something that is not callable raises `TypeError`.

## Modulino Hub

The Modulino LED Matrix is not supported behind a Modulino Hub: connect it to the main bus.
