# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0


from arduino.app_internal.modulino import Modulino, ModulinoHubPort, check_int


class ModulinoPixels(Modulino):
    """Class to handle a Modulino Pixels (8 RGB LEDs)."""

    _TYPE = "pixels"
    LED_COUNT = 8
    """Number of LEDs, with index 0 to 7."""

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoPixels with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the pixels modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def set_pixel(self, idx: int, r: int, g: int, b: int, brightness: int = 25) -> None:
        """Set the color and brightness of one LED.

        Args:
            idx (int): The LED index, 0-7.
            r (int): Red, 0-255.
            g (int): Green, 0-255.
            b (int): Blue, 0-255.
            brightness (int, optional): Brightness in percent, 0-100. Defaults to 25.

        Raises:
            TypeError: If an argument is not an integer.
            ValueError: If an argument is out of range.
            ModulinoError: If the board can't set the LED.
        """
        check_int("idx", idx, 0, self.LED_COUNT - 1)
        for name, value in (("r", r), ("g", g), ("b", b)):
            check_int(name, value, 0, 255)
        check_int("brightness", brightness, 0, 100)
        self._command_modulino(f"set LED {idx}", "set", idx, r, g, b, brightness)

    def set_color(self, idx: int, color: tuple[int, int, int], brightness: int = 25) -> None:
        """Set the color and brightness of one LED.

        Args:
            idx (int): The LED index, 0-7.
            color (tuple[int, int, int]): The color, a `RGBColor` or any `(r, g, b)` tuple with 0-255 per channel.
            brightness (int, optional): Brightness in percent, 0-100. Defaults to 25.

        Raises:
            TypeError: If `color` is not an `(r, g, b)` tuple, or another argument is not an integer.
            ValueError: If an argument is out of range.
            ModulinoError: If the board can't set the LED.
        """
        try:
            r, g, b = color
        except (TypeError, ValueError) as e:
            raise TypeError("color must be an (r, g, b) tuple") from e
        self.set_pixel(idx, r, g, b, brightness)

    def clear_pixel(self, idx: int) -> None:
        """Turn off one LED.

        Args:
            idx (int): The LED index, 0-7.

        Raises:
            TypeError: If `idx` is not an integer.
            ValueError: If `idx` is out of range.
            ModulinoError: If the board can't turn the LED off.
        """
        check_int("idx", idx, 0, self.LED_COUNT - 1)
        self._command_modulino(f"clear LED {idx}", "clear", idx)

    def clear_all_pixels(self) -> None:
        """Turn off all the LEDs.

        Raises:
            ModulinoError: If the board can't turn the LEDs off.
        """
        self._call_modulino("clear LEDs", "clearAll")
