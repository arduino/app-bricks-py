# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from collections.abc import Callable

from arduino.app_internal.modulino import NotifyModulino, ModulinoHubPort, check_callable, check_int


class ModulinoButtons(NotifyModulino):
    """Class to handle a Modulino Buttons."""

    _TYPE = "buttons"

    def __init__(self, i2c_address: int = 0xFF, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoButtons with the given I2C address.

        Args:
            i2c_address (int, optional): The I2C address of the buttons modulino. Defaults to 0xFF: the address is found by autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is out of range.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(i2c_address, hub_port)

    def set_leds(self, led_a: bool, led_b: bool, led_c: bool) -> None:
        """Set the state of the LEDs on the ModulinoButtons.

        Args:
            led_a (bool): State of LED A.
            led_b (bool): State of LED B.
            led_c (bool): State of LED C.

        Raises:
            ModulinoError: If the board can't set the LEDs.
        """
        self._call_modulino("set LEDs", "setLeds", led_a, led_b, led_c)

    def set_on_change_callback(self, callback: Callable[[int, int, int], object]) -> None:
        """Set the callback function to be called when a button state changes.

        The callback will report the current state of each button after the change event (1 pressed, 0 released).
        The callback must accept 3 arguments: button_a, button_b, and button_c.

        The callback runs on a thread of this Modulino started by `App.run()`, not on the main thread of the app, and can call
        the methods of the Modulini. Before `App.run()` the notifications wait, and are delivered when the app starts.
        The notifications are queued while it runs: if it is too slow, the oldest are dropped.

        Args:
            callback (Callable[[int, int, int], object]): The callback function to be called on button state change.
                The callback function should have the following signature:
                def callback(button_a: int, button_b: int, button_c: int) -> None:

        Raises:
            TypeError: If `callback` is not callable.
            ModulinoError: If the board can't start the notifications.
        """
        check_callable(callback)
        self._subscribe_notifications("set callback", callback, 10)

    def remove_on_change_callback(self) -> None:
        """Remove the callback function for button state changes.

        Raises:
            ModulinoError: If the board can't stop the notifications.
        """
        self._unsubscribe_notifications("remove callback")

    def set_debounce(self, ms: int) -> None:
        """Set the debounce time for button state changes.

        Args:
            ms (int): Debounce time in milliseconds. Defaults to 30.

        Raises:
            TypeError: If `ms` is not an integer.
            ValueError: If `ms` is negative.
            ModulinoError: If the board can't set the debounce time.
        """
        check_int("ms", ms, 0)
        self._call_modulino("set debounce", "setDebounce", ms)
