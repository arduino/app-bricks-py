# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0


from arduino.app_internal.modulino import Modulino, ModulinoHubPort


class ModulinoLatchRelay(Modulino):
    """Class to handle a Modulino Latch Relay.

    The relay keeps its position (on or off) when the power is removed, and also when the modulino is stopped.
    """

    _TYPE = "latch_relay"

    UNKNOWN = -1
    """Relay status: unknown, until the first `set()` or `reset()` after the power on."""
    OFF = 0
    """Relay status: off (open circuit)."""
    ON = 1
    """Relay status: on (closed circuit)."""

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoLatchRelay with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the latch relay modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def set(self) -> None:
        """Turn the relay on (close the circuit).

        Raises:
            ModulinoError: If the board can't switch the relay.
        """
        self._call_modulino("set the relay", "set")

    def reset(self) -> None:
        """Turn the relay off (open the circuit).

        Raises:
            ModulinoError: If the board can't switch the relay.
        """
        self._call_modulino("reset the relay", "reset")

    def get_status(self) -> int:
        """Get the relay status.

        Returns:
            int: `ON`, `OFF` or `UNKNOWN` (until the first `set()` or `reset()` after the power on).

        Raises:
            ModulinoError: If the board can't read the status.
        """
        return self._call_modulino("get status", "getStatus")
