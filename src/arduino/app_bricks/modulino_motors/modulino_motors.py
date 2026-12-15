# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import threading
import time
from collections.abc import Callable
from typing import Any, NamedTuple, override

from arduino.app_internal.modulino import NotifyModulino, ModulinoError, ModulinoHubPort, check_bool, check_callable, check_int, check_number


class _MotorsConfig(NamedTuple):
    """Configuration of a Modulino Motors, cached by `ModulinoMotors`."""

    stepper_mode: bool
    half_step: bool
    half_full_scale: bool
    decay: int
    frequency: int


class ModulinoMotors(NotifyModulino):
    """Class to handle a Modulino Motors (two DC motors on channels A and B, or one stepper motor).

    The modulino starts in DC mode. The stepper methods (`move`, `hold`, `release`, `set_half_step`
    and the move complete callback) are available after `set_stepper_mode(True)`.
    `stop()` stops both DC motors and, in stepper mode, releases the coils.

    The configuration (stepper mode, half step, current range, decay mode and frequency) is cached:
    starting the modulino fills it with the defaults read from the board, the setters update it once the
    board applies the value, and the getters return it without reading the module. After a failure or a
    mode change the cache is cleared and the next getter reads the module again. If the module is
    powered off or reconnected, call `stop()` and then `start()`.
    """

    _TYPE = "motors"

    DECAY_SLOW = 0
    """Decay mode: smoother and quieter, slower to follow speed changes."""
    DECAY_MIXED_SLOW = 1
    """Decay mode: mixed, 30% fast and 70% slow."""
    DECAY_MIXED_FAST = 2
    """Decay mode: mixed, 60% fast and 40% slow."""
    DECAY_FAST = 3
    """Decay mode: quick response to changes, more vibration and noise."""

    _CHANNEL_A = 0
    _CHANNEL_B = 1

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None, steps_per_revolution: int | None = None) -> None:
        """Initialize the ModulinoMotors with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the motors modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).
            steps_per_revolution (int, optional): Full steps per shaft revolution of the stepper motor (1 to 32767).
                Required only by `move()`. Defaults to None.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` or `steps_per_revolution` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        if steps_per_revolution is not None:
            check_int("steps_per_revolution", steps_per_revolution, 1, 32767)
        self.steps_per_revolution = steps_per_revolution
        # Reentrant: the setters hold it while _command_modulino clears the cache on a failure
        self._lock = threading.RLock()
        self._cache: _MotorsConfig | None = None  # None: unknown, read from the module when needed
        super().__init__(i2c_address, hub_port)

    def _require_stepper(self, what: str) -> None:
        if not self._config().stepper_mode:
            raise RuntimeError(f"modulino {self.name}: cannot {what}: stepper mode not enabled")

    def _require_dc(self, what: str) -> None:
        if self._config().stepper_mode:
            raise RuntimeError(f"modulino {self.name}: cannot {what}: stepper mode enabled")

    # Any failure clears the cache: the module may have been reset or the value may be partly applied.

    @override
    def _command_modulino(self, what: str, method: str, *args: Any) -> None:
        try:
            super()._command_modulino(what, method, *args)
        except ModulinoError:
            self._clear_cache()
            raise

    @override
    def _read_modulino_value(self, what: str, method: str, *args: Any) -> Any:  # noqa: ANN401 the result type is set by the MCU method
        try:
            return super()._read_modulino_value(what, method, *args)
        except ModulinoError:
            self._clear_cache()
            raise

    def _clear_cache(self) -> None:
        with self._lock:
            self._cache = None

    def _read_status(self) -> tuple[int, _MotorsConfig]:
        """Read the status from the module and refresh the cache with it."""
        with self._lock:
            status = self._read_modulino_value("get status", "getStatus")
            self._cache = _MotorsConfig(
                stepper_mode=bool(status & 0x02),
                half_step=bool(status & 0x04),
                half_full_scale=bool(status & 0x08),
                decay=(status >> 4) & 0x03,
                frequency=(status >> 8) & 0xFFFF,
            )
            return status, self._cache

    def _config(self) -> _MotorsConfig:
        """Return the cached configuration, read from the module when unknown."""
        with self._lock:
            if self._cache is not None:
                return self._cache
            return self._read_status()[1]

    def _set_config(self, what: str, method: str, value: object, **field: object) -> None:
        """Set a value on the board, then update its field of the cache (left unknown if the cache is)."""
        with self._lock:
            self._command_modulino(what, method, value)
            if self._cache is not None:
                self._cache = self._cache._replace(**field)

    @override
    def _begin(self) -> None:
        """DC mode with both motors stopped and the default configuration, read back to fill the cache."""
        with self._lock:
            self._cache = None
            super()._begin()
            # The board restores the defaults in :begin: read them to fill the cache
            self._read_status()

    # Common methods

    def set_stepper_mode(self, enabled: bool) -> None:
        """Switch between DC mode (two DC motors) and stepper mode (one stepper motor).

        Enabling the stepper mode stops the DC motors first.

        Args:
            enabled (bool): True for stepper mode, False for DC mode.

        Raises:
            TypeError: If `enabled` is not a boolean.
            ModulinoError: If the board can't switch the mode.
        """
        check_bool("enabled", enabled)
        with self._lock:
            self._command_modulino("set stepper mode", "setStepperMode", enabled)
            # The module may change other settings with the mode (e.g. half step): read them again when needed
            self._cache = None

    def is_stepper_mode(self) -> bool:
        """Return True if the module is in stepper mode (cached, read from the module when unknown).

        Returns:
            bool: True in stepper mode, False in DC mode.

        Raises:
            ModulinoError: If the mode is unknown and the board can't read the status.
        """
        return self._config().stepper_mode

    def set_decay(self, mode: int) -> None:
        """Set the current decay mode of the motor driver.

        Args:
            mode (int): `DECAY_SLOW`, `DECAY_MIXED_SLOW`, `DECAY_MIXED_FAST` or `DECAY_FAST`.

        Raises:
            TypeError: If `mode` is not an integer.
            ValueError: If `mode` is not a decay mode.
            ModulinoError: If the board can't set the decay mode.
        """
        check_int("mode", mode, self.DECAY_SLOW, self.DECAY_FAST)
        self._set_config("set decay", "setDecay", mode, decay=mode)

    def get_decay(self) -> int:
        """Return the decay mode (cached, read from the module when unknown).

        Returns:
            int: `DECAY_SLOW`, `DECAY_MIXED_SLOW`, `DECAY_MIXED_FAST` or `DECAY_FAST`.

        Raises:
            ModulinoError: If the decay mode is unknown and the board can't read the status.
        """
        return self._config().decay

    def set_half_full_scale(self, enabled: bool) -> None:
        """Set the current range of the motor driver.

        Args:
            enabled (bool): True for up to 1.9 A with better accuracy at low currents,
                False for up to 3.8 A (default).

        Raises:
            TypeError: If `enabled` is not a boolean.
            ModulinoError: If the board can't set the current range.
        """
        check_bool("enabled", enabled)
        self._set_config("set half full scale", "setHalfFullScale", enabled, half_full_scale=enabled)

    def is_half_full_scale(self) -> bool:
        """Return True if the half full scale current range is enabled (cached, read from the module when unknown).

        Returns:
            bool: True for the 1.9 A range, False for the 3.8 A range.

        Raises:
            ModulinoError: If the current range is unknown and the board can't read the status.
        """
        return self._config().half_full_scale

    def get_current_a(self) -> float:
        """Return the current of channel A (in stepper mode, the current of coil A).

        Returns:
            float: The current in milliamps.

        Raises:
            ModulinoError: If the board can't read the current.
        """
        return self._read_modulino_value("get current", "getCurrent", self._CHANNEL_A)

    def get_current_b(self) -> float:
        """Return the current of channel B (in stepper mode, the current of coil B).

        Returns:
            float: The current in milliamps.

        Raises:
            ModulinoError: If the board can't read the current.
        """
        return self._read_modulino_value("get current", "getCurrent", self._CHANNEL_B)

    # DC mode

    def _set_speed(self, channel: int, percent: int) -> None:
        check_int("percent", percent, -100, 100)
        self._require_dc("set speed")
        self._command_modulino("set speed", "setSpeed", channel, percent)

    def set_speed_a(self, percent: int) -> None:
        """Set the speed of the DC motor on channel A, leaving channel B unchanged.

        Args:
            percent (int): The speed from -100 to 100 percent, the sign gives the direction. 0 stops the motor.

        Raises:
            TypeError: If `percent` is not an integer.
            ValueError: If `percent` is out of range.
            RuntimeError: In stepper mode.
            ModulinoError: If the board can't set the speed.
        """
        self._set_speed(self._CHANNEL_A, percent)

    def set_speed_b(self, percent: int) -> None:
        """Set the speed of the DC motor on channel B, leaving channel A unchanged.

        Args:
            percent (int): The speed from -100 to 100 percent, the sign gives the direction. 0 stops the motor.

        Raises:
            TypeError: If `percent` is not an integer.
            ValueError: If `percent` is out of range.
            RuntimeError: In stepper mode.
            ModulinoError: If the board can't set the speed.
        """
        self._set_speed(self._CHANNEL_B, percent)

    def stop_motors(self) -> None:
        """Stop both DC motors.

        Raises:
            RuntimeError: In stepper mode.
            ModulinoError: If the board can't stop the motors.
        """
        self._require_dc("stop motors")
        self._command_modulino("stop motors", "stop")

    def set_frequency(self, hz: int) -> None:
        """Set the PWM frequency of the DC motors.

        Args:
            hz (int): The frequency from 200 to 60000 Hz. Defaults to 20000 Hz, above the audible range.

        Raises:
            TypeError: If `hz` is not an integer.
            ValueError: If `hz` is out of range.
            ModulinoError: If the board can't set the frequency.
        """
        check_int("hz", hz, 200, 60000)
        self._set_config("set frequency", "setFrequency", hz, frequency=hz)

    def get_frequency(self) -> int:
        """Return the PWM frequency of the DC motors (the last value set: the module does not report it).

        Returns:
            int: The frequency in Hz.

        Raises:
            ModulinoError: If the frequency is not cached and the board can't read the status.
        """
        return self._config().frequency

    # Stepper mode

    def move(self, steps: int, rpm: float, release_ms: int = 0, block: bool = False) -> None:
        """Move the stepper motor by a number of steps.

        Requires the stepper mode and `steps_per_revolution`. In half step mode a step is a half step.

        Args:
            steps (int): The number of steps, negative to move backwards.
            rpm (float): The shaft speed in revolutions per minute.
            release_ms (int, optional): 0 keeps the motor holding its position at the end of the move,
                1 to 255 releases the coils that many milliseconds after the end of the move. Defaults to 0.
            block (bool, optional): If True, wait until the move is complete. Defaults to False.

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `rpm` or `release_ms` is out of range.
            RuntimeError: If the stepper mode is not enabled or `steps_per_revolution` is not set.
            ModulinoError: If the board can't move the motor.
        """
        check_int("steps", steps)
        check_number("rpm", rpm)
        if rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}")
        check_int("release_ms", release_ms, 0, 255)
        if self.steps_per_revolution is None:
            raise RuntimeError(f"modulino {self.name}: cannot move: steps_per_revolution not set")
        self._require_stepper("move")
        steps_per_revolution = self.steps_per_revolution * (2 if self.is_half_step() else 1)
        period = int(600000 / (rpm * steps_per_revolution))  # 0.1 ms ticks between steps
        if not 1 <= period <= 65535:
            raise ValueError(f"rpm out of range for {steps_per_revolution} steps per revolution")
        self._command_modulino("move", "move", steps, period, release_ms)
        if block:
            while self.is_busy():
                time.sleep(0.01)

    def is_busy(self) -> bool:
        """Return True while the stepper motor is moving (read from the module).

        Returns:
            bool: True while a move is running.

        Raises:
            ModulinoError: If the board can't read the status.
        """
        return bool(self._read_status()[0] & 0x01)

    def hold(self) -> None:
        """Energize the stepper coils, so the motor holds its position.

        Raises:
            RuntimeError: If the stepper mode is not enabled.
            ModulinoError: If the board can't energize the coils.
        """
        self._require_stepper("hold")
        self._command_modulino("hold", "hold")

    def release(self) -> None:
        """Release the stepper coils, so the motor turns freely.

        Raises:
            RuntimeError: If the stepper mode is not enabled.
            ModulinoError: If the board can't release the coils.
        """
        self._require_stepper("release")
        self._command_modulino("release", "release")

    def set_half_step(self, enabled: bool) -> None:
        """Set half step mode: twice the steps per revolution, smoother movement.

        Args:
            enabled (bool): True for half step, False for full step.

        Raises:
            TypeError: If `enabled` is not a boolean.
            RuntimeError: If the stepper mode is not enabled.
            ModulinoError: If the board can't set the half step mode.
        """
        check_bool("enabled", enabled)
        with self._lock:
            self._require_stepper("set half step")
            self._set_config("set half step", "setHalfStep", enabled, half_step=enabled)

    def is_half_step(self) -> bool:
        """Return True if half step mode is enabled (cached, read from the module when unknown).

        Returns:
            bool: True in half step mode, False in full step mode.

        Raises:
            ModulinoError: If the step mode is unknown and the board can't read the status.
        """
        return self._config().half_step

    def set_on_move_complete_callback(self, callback: Callable[[], object]) -> None:
        """Call a callback each time a stepper move completes.

        Set it before calling `move()`. If a new move starts before the previous one completes,
        the callback is called once, at the end of the last move.

        The callback runs on a thread of this Modulino started by `App.run()`, not on the main thread of the app, and can call
        the methods of the Modulini. Before `App.run()` the notifications wait, and are delivered when the app starts.
        The notifications are queued while it runs: if it is too slow, the oldest are dropped.

        Args:
            callback (Callable[[], object]): Called with no arguments:
                def callback() -> None:

        Raises:
            TypeError: If `callback` is not callable.
            RuntimeError: If the stepper mode is not enabled.
            ModulinoError: If the board can't start the notifications.
        """
        self._require_stepper("set move complete callback")
        check_callable(callback)

        # The MCU notifies 3 integers: busy (always 0) and two unused values
        def handler(_busy: int, _unused1: int, _unused2: int) -> None:
            callback()

        self._subscribe_notifications("set callback", handler, 20)

    def remove_on_move_complete_callback(self) -> None:
        """Remove the move complete callback.

        Raises:
            ModulinoError: If the board can't stop the notifications.
        """
        self._unsubscribe_notifications("remove callback")
