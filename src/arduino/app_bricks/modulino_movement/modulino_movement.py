# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from collections.abc import Callable
from typing import NamedTuple

from arduino.app_internal.modulino import NotifyModulino, ModulinoHubPort, check_callable, check_int


class MovementSample(NamedTuple):
    """A movement sample of a Modulino Movement.

    It is a tuple `(x, y, z, roll, pitch, yaw)`, so it can be unpacked (`x, y, z, roll, pitch, yaw = sample`)
    or read by field (`sample.x`).
    """

    x: float
    """Acceleration on the X axis, in g."""
    y: float
    """Acceleration on the Y axis, in g."""
    z: float
    """Acceleration on the Z axis, in g."""
    roll: float
    """Angular rate around the X axis, in degrees per second."""
    pitch: float
    """Angular rate around the Y axis, in degrees per second."""
    yaw: float
    """Angular rate around the Z axis, in degrees per second."""


class ModulinoMovement(NotifyModulino):
    """Class to handle a Modulino Movement (accelerometer and gyroscope)."""

    _TYPE = "movement"
    _LATEST_ONLY = True  # a stream of samples: only the latest one counts

    def __init__(self, i2c_address: int = 0x6A, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoMovement with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the movement modulino. Defaults to 0x6A.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def get_sample(self) -> MovementSample:
        """Get a movement sample.

        Returns:
            MovementSample: The movement sample containing x, y, z, roll, pitch, and yaw values.

        Raises:
            ModulinoError: If the board can't read the sample.
        """
        what = "get movement sample"
        # Data are cached in the MCU: the "update" call refreshes the cache read by the getters below.
        self._call_modulino(what, "update")
        return MovementSample(
            x=self._call_modulino(what, "getX"),
            y=self._call_modulino(what, "getY"),
            z=self._call_modulino(what, "getZ"),
            roll=self._call_modulino(what, "getRoll"),
            pitch=self._call_modulino(what, "getPitch"),
            yaw=self._call_modulino(what, "getYaw"),
        )

    def start_sample(self, ms: int, callback: Callable[[MovementSample], object]) -> None:
        """Start sampling movement data at the specified interval.

        The callback function will be called with each movement sample as an argument
        at the specified interval.
        To stop sampling, call the `stop_sample` method.
        The callback runs on a thread of this Modulino started by `App.run()`, not on the main thread of the app, and can call
        the methods of the Modulini. Before `App.run()` the notifications wait, and are delivered when the app starts.
        If it is slower than the interval, it gets the latest sample: the ones in between are skipped.

        Args:
            ms (int): The sampling interval in milliseconds (minimum 100 ms).
            callback (Callable[[MovementSample], object]): Called with each sample:
                  def callback(sample: MovementSample) -> None:

        Raises:
            TypeError: If `ms` is not an integer or `callback` is not callable.
            ValueError: If `ms` is less than 100.
            ModulinoError: If the board can't start the sampling.
        """
        check_int("ms", ms, 100)
        check_callable(callback)

        # The MCU notifies the 6 values of the sample
        def handler(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> None:
            callback(MovementSample(x, y, z, roll, pitch, yaw))

        self._subscribe_notifications("start sampling", handler, ms)

    def stop_sample(self) -> None:
        """Stop sampling movement data.

        Raises:
            ModulinoError: If the board can't stop the sampling.
        """
        self._unsubscribe_notifications("stop sampling")
