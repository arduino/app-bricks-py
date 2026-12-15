# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Shared code of the Modulino bricks: the base classes, the hub and the errors."""

import queue
from collections.abc import Callable
from typing import Any, NamedTuple, override

from arduino.app_utils import AppError, Bridge, Logger, brick

_CONNECT_HINT = (
    "Check that the Modulino is connected to the Qwiic connector of the board (or to the hub port given) "
    "and, if you changed its I2C address, that you pass the new one."
)
_SKETCH_HINT = "Check that the sketch of the app is running: the Modulino brick adds the ModulinoBridge library to it."
_DUPLICATE_HINT = "Another Modulino of the same type may already use this I2C address on the same bus or hub port."

logger = Logger("Modulino")


class ModulinoError(AppError):
    """Raised when the board can't do an operation on a Modulino, for example because the Modulino doesn't answer.

    Invalid arguments raise `TypeError` or `ValueError` instead.
    """


def check_int(name: str, value: object, minimum: int | None = None, maximum: int | None = None) -> None:
    """Raise TypeError if `value` is not an integer, ValueError if it is out of `minimum`..`maximum`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and maximum is not None and not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    if minimum is not None and maximum is None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def check_number(name: str, value: object) -> None:
    """Raise TypeError if `value` is not an int or a float (bool excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")


def check_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean, got {type(value).__name__}")


def check_callable(callback: object) -> None:
    if not callable(callback):
        raise TypeError("callback must be callable")


class RGBColor(NamedTuple):
    """An RGB color, 0-255 per channel.

    It is a tuple `(r, g, b)`, so it can be unpacked (`r, g, b = color`) and passed to libraries
    that take an RGB tuple, such as Pillow. OpenCV takes colors in BGR order: pass `color[::-1]`.
    """

    r: int
    """Red, 0-255."""
    g: int
    """Green, 0-255."""
    b: int
    """Blue, 0-255."""


HUB_PORT_COUNT = 8


class ModulinoHubPort:
    """A port of a Modulino Hub. Get it with `ModulinoHub.port()` and pass it to a Modulino constructor."""

    def __init__(self, hub_address: int, port: int) -> None:
        """Initialize a ModulinoHubPort.

        Args:
            hub_address (int): The I2C address of the hub.
            port (int): The port number, 0-7.
        """
        self.hub_address = hub_address
        self.port = port


def _check_hub_port(hub_port: object) -> None:
    """Raise TypeError if `hub_port` is neither None nor a ModulinoHubPort."""
    if hub_port is not None and not isinstance(hub_port, ModulinoHubPort):
        raise TypeError("hub_port must be a ModulinoHubPort, get it with ModulinoHub.port()")


class ModulinoHub:
    """Modulino Hub (I2C multiplexer with 8 ports).

    It holds no resources: the hub is created on the MCU together with the first
    Modulino that uses one of its ports, and released with the last one.
    """

    def __init__(self, address: int = 0x70) -> None:
        """Initialize a ModulinoHub with the given I2C address.

        Args:
            address (int): The I2C address of the hub, set by the A0-A2 jumpers (0x70-0x77). Defaults to 0x70.

        Raises:
            TypeError: If `address` is not an integer.
            ValueError: If `address` is not between 0x70 and 0x77.
        """
        check_int("address", address)
        if not 0x70 <= address <= 0x77:
            raise ValueError(f"invalid hub address 0x{address:x}, must be 0x70-0x77")
        self.address = address

    def port(self, n: int) -> ModulinoHubPort:
        """Get a port of the hub.

        Args:
            n (int): The port number, 0-7.

        Returns:
            ModulinoHubPort: The port, to pass as `hub_port` to a Modulino constructor.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n` is not between 0 and 7.
        """
        check_int("n", n, 0, HUB_PORT_COUNT - 1)
        return ModulinoHubPort(self.address, n)


@brick
class Modulino:
    """Base class of the Modulini.

    Don't instantiate it: use the class of your Modulino (`ModulinoThermo`, `ModulinoButtons`, ...).
    Each subclass sets `_TYPE`, the type name known by the MCU.

    The constructor starts the Modulino (`_begin`), so its methods can be called right away, before `App.run()`.
    A subclass that overrides `_begin` sets the attributes it uses before calling `super().__init__()`.
    """

    _TYPE = ""

    def __init__(self, i2c_address: int, hub_port: ModulinoHubPort | None = None) -> None:
        """Create the Modulino on the board and start it.

        Args:
            i2c_address (int): The I2C address of the Modulino, 0xFF for autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If `Modulino` is instantiated directly, or an argument has the wrong type.
            ValueError: If `i2c_address` is not between 0x00 and 0xFF.
            ModulinoError: If the board can't create the Modulino, or the Modulino doesn't answer.
        """
        if not type(self)._TYPE:
            raise TypeError("Modulino is a base class: use the class of your Modulino, e.g. ModulinoThermo")
        check_int("i2c_address", i2c_address, 0x00, 0xFF)
        _check_hub_port(hub_port)
        self.i2c_address = i2c_address
        self.hub_address = hub_port.hub_address if hub_port is not None else 0
        self.port = hub_port.port if hub_port is not None else 0
        # The MCU builds the RPC name and returns "" if the modulino can't be created
        # (e.g. a modulino of the same type and address already exists on the same bus or hub port).
        # The name is also the key the MCU uses in delete_modulino and poll_subscribe/unsubscribe.
        error = f"cannot create modulino {self._TYPE} at 0x{i2c_address:x}{self._location()}"
        try:
            name = Bridge.call("create_modulino", self._TYPE, i2c_address, self.hub_address, self.port)
        except Exception as e:
            raise ModulinoError(error, hint=_SKETCH_HINT) from e
        if not isinstance(name, str) or not name:
            raise ModulinoError(error, hint=_DUPLICATE_HINT)
        self.name = name
        # Started here and not only by App.run(): the methods called before App.run() reach the device
        # (the address is found by :begin) and their settings are not reset by a later start
        self._modulino_initialized = False
        self._begin()
        self._modulino_initialized = True

    def _location(self) -> str:
        return f" on hub 0x{self.hub_address:x} port {self.port}" if self.hub_address else ""

    def _begin(self) -> None:
        """Initialize the Modulino on the board and put it in its default state."""
        if not self._call_modulino("start", "begin"):
            raise ModulinoError(f"modulino {self.name}: cannot start", hint=_CONNECT_HINT)

    def start(self) -> None:
        """Start the Modulino again after `stop()`: the board initializes it and puts it in its default state.

        The Modulino is already started when it is created, so this does nothing until `stop()` is called:
        `App.run()` calls it and keeps the settings made before.

        Raises:
            ModulinoError: If the Modulino doesn't answer.
        """
        if self._modulino_initialized:
            return
        self._begin()
        self._modulino_initialized = True

    def stop(self) -> None:
        """Stop the Modulino: the board stops its notifications and turns its outputs off.

        The outputs are the motors, LEDs, sound and vibration; the Latch Relay keeps its position.
        The settings go back to the defaults. Call `start()` to use the Modulino again.

        Raises:
            ModulinoError: If the board can't stop the Modulino.
        """
        self._modulino_initialized = False  # first: also after a failed stop, start() initializes the Modulino again
        Bridge.notify("delete_modulino", self.name)

    # Helpers for the RPC methods of the modulino, named "<name>:<method>" on the MCU.
    # `what` describes the operation in the error message: "modulino <name>: cannot <what>".

    def _call_modulino(self, what: str, method: str, *args: Any) -> Any:  # noqa: ANN401 the result type is set by the MCU method
        """Call an RPC method and return its result as is (None for the void methods)."""
        try:
            return Bridge.call(f"{self.name}:{method}", *args)
        except Exception as e:
            raise ModulinoError(f"modulino {self.name}: cannot {what}") from e

    def _command_modulino(self, what: str, method: str, *args: Any) -> None:
        """Call an RPC method that returns True on success."""
        if not self._call_modulino(what, method, *args):
            raise ModulinoError(f"modulino {self.name}: cannot {what}")

    def _read_modulino_value(self, what: str, method: str, *args: Any) -> Any:  # noqa: ANN401 the result type is set by the MCU method
        """Call an RPC method that returns a negative value when the read fails."""
        value = self._call_modulino(what, method, *args)
        if value < 0:
            raise ModulinoError(f"modulino {self.name}: cannot {what}: read failed")
        return value


class NotifyModulino(Modulino):
    """Base class of the Modulini that notify the app: a change of an input, a sample, the end of a move or of an animation.

    The board sends the notifications through the bridge, whose thread only queues them. `App.run()` starts a loop of
    the Modulino (`@brick.loop`) that takes them from the queue one at a time, in order, and calls `_on_change` with
    the values notified. The Modulini that don't notify derive from `Modulino` and have no thread.

    The notifications that arrive before `App.run()` wait in the queue and are delivered when the app starts.
    The queue is bounded: when it is full the oldest notification is dropped. A subclass with `_LATEST_ONLY`
    keeps only the latest one (a stream of samples, where only the last one counts).
    """

    _QUEUE_SIZE = 32
    _LATEST_ONLY = False
    _LOOP_TIMEOUT_S = 0.1  # the loop returns at least this often, so App sees the app stopping

    def __init__(self, i2c_address: int, hub_port: ModulinoHubPort | None = None) -> None:
        """Create the Modulino on the board and start it, see `Modulino`.

        Args:
            i2c_address (int): The I2C address of the Modulino, 0xFF for autoscan.
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If an argument has the wrong type.
            ValueError: If `i2c_address` is not between 0x00 and 0xFF.
            ModulinoError: If the board can't create the Modulino, or the Modulino doesn't answer.
        """
        # Before super().__init__(): a subclass may provide the RPC callback in _begin
        self._notifications: queue.Queue[tuple[Any, ...]] = queue.Queue(1 if self._LATEST_ONLY else self._QUEUE_SIZE)
        self._notification_handler: Callable[..., object] | None = None  # called by _on_change, None without one
        self._dropped = False  # the warning on dropped notifications is logged once
        super().__init__(i2c_address, hub_port)

    @override
    def stop(self) -> None:
        self._notification_handler = None
        self._drop_notifications()
        super().stop()

    # The bridge calls _notified_rpc_callback, which queues the notification; the loop of the Modulino calls _on_change.

    def _subscribe_notifications(self, what: str, handler: Callable[..., object], period_ms: int) -> None:
        """Call `handler` with the values of each notification, which the board checks every `period_ms`."""
        self._drop_notifications()  # the notifications queued for the previous handler
        self._notification_handler = handler
        try:
            Bridge.provide(f"{self.name}_callback", self._notified_rpc_callback)
            Bridge.notify("poll_subscribe", self.name, period_ms)
        except Exception as e:
            self._notification_handler = None
            raise ModulinoError(f"modulino {self.name}: cannot {what}") from e

    def _unsubscribe_notifications(self, what: str) -> None:
        """Stop the notifications of the modulino: the queued ones are dropped."""
        self._notification_handler = None
        self._drop_notifications()
        try:
            Bridge.notify("poll_unsubscribe", self.name)
        except Exception as e:
            raise ModulinoError(f"modulino {self.name}: cannot {what}") from e

    def _notified_rpc_callback(self, *values: Any) -> None:  # noqa: ANN401 the values notified by the MCU
        """Handler of the RPC callback of the modulino, on the bridge thread: it only queues the notification.

        A notification without a handler is dropped. When the queue is full the oldest notification is dropped.
        """
        if self._notification_handler is None:
            return
        while True:
            try:
                self._notifications.put_nowait(values)
                return
            except queue.Full:
                try:
                    self._notifications.get_nowait()
                except queue.Empty:
                    pass  # the loop took it in the meantime
                if not self._LATEST_ONLY and not self._dropped:
                    self._dropped = True
                    logger.warning(f"modulino {self.name}: the callback is slower than the notifications, the oldest ones are dropped")

    def _drop_notifications(self) -> None:
        while True:
            try:
                self._notifications.get_nowait()
            except queue.Empty:
                return

    @brick.loop
    def _dispatch_notifications(self) -> None:
        """Take one notification from the queue and call `_on_change` with its values: run by App in a thread of the Modulino."""
        try:
            values = self._notifications.get(timeout=self._LOOP_TIMEOUT_S)
        except queue.Empty:
            return  # App calls it again while the app runs
        try:
            self._on_change(*values)
        except Exception:
            # Caught here: an exception that leaves a loop of a brick ends its thread
            logger.exception(f"modulino {self.name}: the callback raised an exception")

    def _on_change(self, *values: Any) -> None:  # noqa: ANN401 the values notified by the MCU
        """Handle a notification, on the loop of the Modulino: call the handler with its values, if there is one."""
        handler = self._notification_handler
        if handler is not None:
            handler(*values)
