# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import time

from arduino.app_internal.modulino import Modulino, ModulinoHubPort, check_int


class ModulinoVibro(Modulino):
    """Class to handle a Modulino Vibro (vibration motor)."""

    _TYPE = "vibro"

    STOP = 0
    """Power level: no vibration."""
    GENTLE = 25
    """Power level: soft vibration."""
    MODERATE = 30
    """Power level: moderate vibration."""
    MEDIUM = 35
    """Power level: medium vibration."""
    INTENSE = 40
    """Power level: intense vibration."""
    POWERFUL = 45
    """Power level: powerful vibration."""
    MAXIMUM = 50
    """Power level: strongest vibration."""

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoVibro with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the vibro modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def on(self, duration_ms: int, power: int = MAXIMUM, block: bool = False) -> None:
        """Vibrate for the given time.

        The modulino stops by itself after `duration_ms`. By default the call returns right away.

        Args:
            duration_ms (int): The vibration duration in milliseconds.
            power (int, optional): The power level, `STOP` (0) to `MAXIMUM` (50). Any value in between
                is allowed, the named levels are `GENTLE`, `MODERATE`, `MEDIUM`, `INTENSE` and `POWERFUL`. Defaults to `MAXIMUM`.
            block (bool, optional): If True, wait `duration_ms` and then call `off()`. Defaults to False.

        Raises:
            TypeError: If `duration_ms` or `power` is not an integer.
            ValueError: If `duration_ms` is negative or `power` is out of range.
            ModulinoError: If the board can't start the vibration.
        """
        check_int("duration_ms", duration_ms, 0)
        check_int("power", power, self.STOP, self.MAXIMUM)
        self._command_modulino("turn on", "on", duration_ms, power)
        if block:
            time.sleep(duration_ms / 1000)
            self.off()

    def off(self) -> None:
        """Stop the vibration.

        Raises:
            ModulinoError: If the board can't stop the vibration.
        """
        self._call_modulino("turn off", "off")
