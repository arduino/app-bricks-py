# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from collections.abc import Callable

from arduino.app_internal.modulino import NotifyModulino, ModulinoHubPort, check_callable, check_int


class ModulinoDistance(NotifyModulino):
    """Class to handle a Modulino Distance (time-of-flight sensor, I2C address 0x29).

    Starting it waits up to 50 ms for the first measure, so the first `get_distance()` is already valid.
    """

    _TYPE = "distance"
    I2C_ADDRESS = 0x29

    FAR = 0
    """Proximity state: nothing closer than the threshold."""
    NEAR = 1
    """Proximity state: an object is closer than the threshold."""

    def __init__(self, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoDistance.

        Args:
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If `hub_port` is not a ModulinoHubPort.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(self.I2C_ADDRESS, hub_port)

    def get_distance(self) -> float:
        """Get the last measured distance.

        Returns:
            float: The distance in millimeters, NaN if the measure is not valid (e.g. nothing in range).

        Raises:
            ModulinoError: If the board can't read the distance.
        """
        return self._call_modulino("get distance", "getDistance")

    def set_threshold_callback(self, threshold_mm: int, callback: Callable[[int, int], object], hysteresis_mm: int = 20) -> None:
        """Call a callback when an object enters or leaves the zone closer than a threshold.

        The state becomes `NEAR` when the distance goes below `threshold_mm` and goes back
        to `FAR` only when it rises above `threshold_mm + hysteresis_mm`, so an object standing
        on the threshold does not flood the callback. The callback is called only on state changes.
        A new state must be confirmed by the following measures: `NEAR` only if they are still below
        `threshold_mm`, `FAR` only if they are still above `threshold_mm + hysteresis_mm`.
        An invalid measure (e.g. nothing in range) counts as `FAR`.
        Calling this again restarts from `FAR`, so an object already near is notified as `NEAR` again.

        This runs through the Linux side and is not a safety-rated emergency stop.

        The callback runs on a thread of this Modulino started by `App.run()`, not on the main thread of the app, and can call
        the methods of the Modulini. Before `App.run()` the notifications wait, and are delivered when the app starts.
        The notifications are queued while it runs: if it is too slow, the oldest are dropped.

        Args:
            threshold_mm (int): The threshold distance in millimeters.
            callback (Callable[[int, int], object]): Called with the new state (`NEAR` or `FAR`)
                and the distance in millimeters (-1 if not valid):
                def callback(state: int, distance_mm: int) -> None:
            hysteresis_mm (int, optional): The hysteresis in millimeters. Defaults to 20.

        Raises:
            TypeError: If `threshold_mm` or `hysteresis_mm` is not an integer, or `callback` is not callable.
            ValueError: If `threshold_mm` is not positive, `hysteresis_mm` is negative or their sum is above 32767.
            ModulinoError: If the board can't set the threshold or start the notifications.
        """
        check_int("threshold_mm", threshold_mm, 1)
        check_int("hysteresis_mm", hysteresis_mm, 0)
        if threshold_mm + hysteresis_mm > 32767:
            raise ValueError(f"threshold_mm + hysteresis_mm must be at most 32767, got {threshold_mm + hysteresis_mm}")
        check_callable(callback)
        self._command_modulino("set threshold", "setThreshold", threshold_mm, hysteresis_mm)

        # The MCU notifies 3 integers, the third is unused
        def handler(state: int, distance_mm: int, _unused: int) -> None:
            callback(state, distance_mm)

        self._subscribe_notifications("set callback", handler, 20)  # the sensor measures every 20 ms

    def remove_threshold_callback(self) -> None:
        """Remove the threshold callback.

        Raises:
            ModulinoError: If the board can't stop the notifications.
        """
        self._unsubscribe_notifications("remove callback")

    def set_debounce(self, ms: int) -> None:
        """Set how long a new state must be stable before the callback is called.

        Defaults to 0: a state change is confirmed by the next measure (about 20 ms).

        Args:
            ms (int): Debounce time in milliseconds.

        Raises:
            TypeError: If `ms` is not an integer.
            ValueError: If `ms` is negative.
            ModulinoError: If the board can't set the debounce time.
        """
        check_int("ms", ms, 0)
        self._call_modulino("set debounce", "setDebounce", ms)
