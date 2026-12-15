# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Shared code of the Modulino bricks (arduino.app_bricks.modulino_*). Not a brick: import the Modulini from their bricks."""

from .modulino import (
    Modulino,
    ModulinoError,
    ModulinoHub,
    ModulinoHubPort,
    NotifyModulino,
    RGBColor,
    HUB_PORT_COUNT,
    check_int,
    check_number,
    check_bool,
    check_callable,
)

__all__ = [
    "Modulino",
    "ModulinoError",
    "ModulinoHub",
    "ModulinoHubPort",
    "NotifyModulino",
    "RGBColor",
    "HUB_PORT_COUNT",
    "check_int",
    "check_number",
    "check_bool",
    "check_callable",
]
