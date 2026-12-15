# SPDX-FileCopyrightText: Copyright (C) ARDUINO SRL (http://www.arduino.cc)
# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0


from arduino.app_internal.modulino import Modulino, ModulinoHubPort, RGBColor


class ModulinoLight(Modulino):
    """Class to handle a Modulino Light (color and ambient light sensor, I2C address 0x53).

    Every getter takes a new measure of all the sensors, so it can take up to 200 ms.
    """

    _TYPE = "light"
    I2C_ADDRESS = 0x53

    def __init__(self, hub_port: ModulinoHubPort | None = None) -> None:
        """Initialize the ModulinoLight.

        Args:
            hub_port (ModulinoHubPort, optional): The hub port the Modulino is connected to. Defaults to None (main bus).

        Raises:
            TypeError: If `hub_port` is not a ModulinoHubPort.
            ModulinoError: If the board can't create the Modulino.
        """
        super().__init__(self.I2C_ADDRESS, hub_port)

    def get_lux(self) -> int:
        """Get the illuminance.

        Returns:
            int: The illuminance in lux.

        Raises:
            ModulinoError: If the measure fails.
        """
        return self._read_modulino_value("get lux", "getLux")

    def get_ambient_light(self) -> int:
        """Get the raw ambient light.

        Returns:
            int: The raw ambient light measure of the sensor (not converted to lux).

        Raises:
            ModulinoError: If the measure fails.
        """
        return self._read_modulino_value("get ambient light", "getAmbientLight")

    def get_ir(self) -> int:
        """Get the raw infrared light.

        Returns:
            int: The raw infrared measure of the sensor.

        Raises:
            ModulinoError: If the measure fails.
        """
        return self._read_modulino_value("get infrared light", "getIR")

    def get_color(self) -> RGBColor:
        """Get the color seen by the sensor.

        Returns:
            RGBColor: The color, 0-255 per channel.

        Raises:
            ModulinoError: If the measure fails.
        """
        # The MCU packs the color as 0x00RRGGBB
        packed: int = self._read_modulino_value("get color", "getColor")
        return RGBColor((packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF)
