# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from collections.abc import Callable, Sequence
from typing import override

from arduino.app_internal.modulino import NotifyModulino, ModulinoError, check_bool, check_callable, check_int
from arduino.app_utils import Bridge
from arduino.app_utils.ledmatrix import MODULINO_MATRIX, Frame, FrameDesigner


class ModulinoLEDMatrix(NotifyModulino):
    """Class to handle a Modulino LED Matrix (12x8 LEDs).

    Frames are `Frame` objects of 12x8 pixels (`MODULINO_MATRIX`), create them with `designer()`.
    The matrix is monochrome by default, `set_grayscale(True)` enables 16 brightness levels.
    The LED matrix is not supported on a Modulino Hub: connect it to the main bus.
    """

    _TYPE = "led_matrix"

    MAX_FRAMES = 20
    """Maximum number of frames of an animation (MODULINO_LED_MATRIX_MAX_FRAMES of the sketch library)."""

    _MODE_MONOCHROME = 0
    _MODE_GRAYSCALE = 1
    _GRAYSCALE_LEVELS = 16

    def __init__(self, i2c_address: int = 0x39) -> None:
        """Initialize the ModulinoLEDMatrix with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the LED matrix, 0x08 to 0x77. Defaults to 0x39.

        Raises:
            TypeError: If `i2c_address` is not an integer.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        check_int("i2c_address", i2c_address)
        if not 0x08 <= i2c_address <= 0x77:
            raise ValueError(f"i2c_address must be between 0x08 and 0x77, got 0x{i2c_address:x}")
        self._grayscale = False  # before super().__init__(), which calls _begin
        super().__init__(i2c_address)

    @override
    def _begin(self) -> None:
        """Monochrome mode, and the callback of the end of the animations provided."""
        super()._begin()
        self._grayscale = False

        # Always provided: the MCU notifies (3 unused integers) the end of every animation without loop,
        # dropped while no callback is set
        try:
            Bridge.provide(f"{self.name}_callback", self._notified_rpc_callback)
        except Exception as e:
            raise ModulinoError(f"modulino {self.name}: cannot start") from e

    @property
    def brightness_levels(self) -> int:
        """Number of brightness levels shown by the matrix: 2 in monochrome mode, 16 in grayscale mode."""
        return self._GRAYSCALE_LEVELS if self._grayscale else 2

    def designer(self) -> FrameDesigner:
        """Return a FrameDesigner for this matrix: 12x8 frames with the brightness levels of the current mode.

        Returns:
            FrameDesigner: The designer, e.g. `matrix.designer().empty()` for a blank frame.
        """
        return FrameDesigner(MODULINO_MATRIX, self.brightness_levels)

    def set_grayscale(self, enabled: bool) -> None:
        """Set the display mode.

        Args:
            enabled (bool): True for grayscale (16 brightness levels), False for monochrome (on/off).

        Raises:
            TypeError: If `enabled` is not a boolean.
            ModulinoError: If the board can't set the mode.
        """
        check_bool("enabled", enabled)
        mode = self._MODE_GRAYSCALE if enabled else self._MODE_MONOCHROME
        self._command_modulino("set the mode", "setMode", mode)
        self._grayscale = enabled

    def is_grayscale(self) -> bool:
        """Return True if the matrix is in grayscale mode.

        Returns:
            bool: True in grayscale mode, False in monochrome mode.
        """
        return self._grayscale

    def _check_frame(self, frame: object) -> None:
        if not isinstance(frame, Frame):
            raise TypeError(f"frame must be a Frame, got {type(frame).__name__}")
        if (frame.width, frame.height) != MODULINO_MATRIX:
            raise ValueError(f"frame must be {MODULINO_MATRIX.width}x{MODULINO_MATRIX.height}, got {frame.width}x{frame.height}")

    def draw(self, frame: Frame) -> None:
        """Show a frame on the matrix. A running animation is stopped.

        In monochrome mode the pixels with a value greater than 0 are on. In grayscale mode the values are
        rescaled from the frame brightness levels to the 16 levels of the matrix.

        Args:
            frame (Frame): A 12x8 frame, with any number of brightness levels.

        Raises:
            TypeError: If `frame` is not a Frame.
            ValueError: If `frame` is not 12x8.
            ModulinoError: If the board can't draw the frame.
        """
        self._check_frame(frame)
        pixels = frame.to_bytes(self._GRAYSCALE_LEVELS) if self._grayscale else frame.to_bytes()
        self._command_modulino("draw", "draw", pixels)

    def clear(self) -> None:
        """Turn off every LED. A running animation is stopped.

        Raises:
            ModulinoError: If the board can't clear the matrix.
        """
        self.draw(Frame.empty(MODULINO_MATRIX))

    def play_animation(self, frames: Sequence[tuple[Frame, int] | tuple[Frame, int, str]], loop: bool = False) -> None:
        """Play an animation on the matrix, the frames are timed by the board.

        The frames are shown on/off (a pixel is on when its value is greater than 0), also in grayscale mode.
        The call returns right away. A new animation replaces the running one, `draw()` and `clear()` stop it.
        Without loop, the callback set with `on_animation_end_callback()` is called when the animation ends.

        Args:
            frames (Sequence[tuple[Frame, int] | tuple[Frame, int, str]]): `(frame, duration_ms)` or `(frame, duration_ms, label)`
                items, as taken by `sequence_to_c()`: 12x8 frames shown for `duration_ms` milliseconds each, up to `MAX_FRAMES`.
            loop (bool, optional): If True, repeat the animation until it is stopped. Defaults to False.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `frames` is empty, has more than `MAX_FRAMES` items, or has a frame that is not 12x8 or a negative duration.
            ModulinoError: If the board can't play the animation.
        """
        if not frames:
            raise ValueError("frames must not be empty")
        if len(frames) > self.MAX_FRAMES:
            raise ValueError(f"too many frames: {len(frames)}, the maximum is {self.MAX_FRAMES}")
        check_bool("loop", loop)
        entries: list[list[int]] = []
        for item in frames:
            frame, duration_ms = item[0], item[1]
            self._check_frame(frame)
            check_int("duration_ms", duration_ms, 0, 0x7FFFFFFF)
            entries.append([*frame.to_words(), duration_ms])  # 3 words + duration
        what = "play animation"
        self._call_modulino(what, "stop_animation")  # drops the frames of the previous animation
        try:
            for entry in entries:
                Bridge.notify(f"{self.name}:load_frame", entry)
        except Exception as e:
            raise ModulinoError(f"modulino {self.name}: cannot {what}") from e
        count = self._call_modulino(what, "play_animation", loop)
        if count != len(entries):
            raise ModulinoError(f"modulino {self.name}: cannot {what}: {count} of {len(entries)} frames loaded")
        try:
            # Starts the playback: the MCU shows the first frame right away, then sets the
            # polling period to the duration of each frame and unsubscribes at the end.
            Bridge.notify("poll_subscribe", self.name, 1)
        except Exception as e:
            raise ModulinoError(f"modulino {self.name}: cannot {what}") from e

    def stop_animation(self) -> None:
        """Stop the animation, the current frame stays on the matrix.

        Raises:
            ModulinoError: If the board can't stop the animation.
        """
        self._call_modulino("stop animation", "stop_animation")

    def on_animation_end_callback(self, callback: Callable[[], object]) -> None:
        """Call a callback each time an animation without loop ends, after the duration of its last frame.

        An animation stopped by `stop_animation()`, `draw()`, `clear()` or a new `play_animation()` does not call it.
        The callback runs on a thread of this Modulino started by `App.run()`, not on the main thread of the app, and can call
        the methods of the Modulini. Before `App.run()` the notifications wait, and are delivered when the app starts.

        Args:
            callback (Callable[[], object]): Called with no arguments:
                def callback() -> None:

        Raises:
            TypeError: If `callback` is not callable.
        """
        check_callable(callback)

        def handler(_unused0: int, _unused1: int, _unused2: int) -> None:
            callback()

        self._notification_handler = handler

    def remove_on_animation_end_callback(self) -> None:
        """Remove the animation end callback."""
        self._notification_handler = None
        self._drop_notifications()
