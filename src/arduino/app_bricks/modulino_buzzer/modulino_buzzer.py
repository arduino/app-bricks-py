# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0


from arduino.app_internal.modulino import Modulino, ModulinoHubPort, check_int


class ModulinoBuzzer(Modulino):
    """Class to handle a Modulino Buzzer."""

    _TYPE = "buzzer"

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoBuzzer with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the buzzer modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def play_tone(self, frequency: int, duration_ms: int) -> None:
        """Play a tone on the buzzer.

        Args:
            frequency (int): The tone frequency in Hz.
            duration_ms (int): The tone duration in milliseconds.

        Raises:
            TypeError: If `frequency` or `duration_ms` is not an integer.
            ValueError: If `frequency` or `duration_ms` is negative.
            ModulinoError: If the board can't play the tone.
        """
        check_int("frequency", frequency, 0)
        check_int("duration_ms", duration_ms, 0)
        self._command_modulino("play tone", "tone", frequency, duration_ms)

    def stop_tone(self) -> None:
        """Stop the tone currently playing on the buzzer.

        Raises:
            ModulinoError: If the board can't stop the tone.
        """
        self._call_modulino("stop tone", "noTone")
