# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0


from arduino.app_internal.modulino import Modulino, ModulinoHubPort


class ModulinoThermo(Modulino):
    """Class to handle a Modulino Thermo (temperature and humidity sensor, I2C address 0x44)."""

    _TYPE = "thermo"
    I2C_ADDRESS = 0x44

    def __init__(self, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoThermo.

        Args:
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If `hub_port` is not a ModulinoHubPort.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(self.I2C_ADDRESS, hub_port)

    def get_humidity(self) -> float:
        """Get the humidity.

        Returns:
            float: The relative humidity in percent.

        Raises:
            ModulinoError: If the board can't read the humidity.
        """
        return self._call_modulino("get humidity", "getHumidity")

    def get_temperature(self) -> float:
        """Get the temperature.

        Returns:
            float: The temperature in degrees Celsius.

        Raises:
            ModulinoError: If the board can't read the temperature.
        """
        return self._call_modulino("get temperature", "getTemperature")
