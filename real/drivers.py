# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

"""Extension points for the future hardware runner; dry-run does not import these."""

from collections.abc import Callable, Mapping
from typing import Protocol


class JointDriver(Protocol):
    """Boundary in controller-native joint names and units."""

    def read_positions(self) -> tuple[float, Mapping[str, float]]:
        """Return a monotonic timestamp and measured positions by native joint name."""
        ...

    def send_position_targets(self, targets: Mapping[str, float]) -> None: ...

    def is_healthy(self) -> bool: ...

    def stop(self) -> None: ...


class ArmDriver(JointDriver, Protocol):
    """Aubo i5, Panda, or a future arm controller."""


class HandDriver(JointDriver, Protocol):
    """Sharpa hand controller, independent of the arm model."""


# Future driver registration. Keep controller-name, sign, zero and unit mapping in the
# respective hardware adapter; do not assume the canonical model names are SDK names.
ARM_DRIVER_FACTORIES: dict[str, Callable[[], ArmDriver] | None] = {"aubo_i5": None, "panda": None}
HAND_DRIVER_FACTORY: Callable[[], HandDriver] | None = None
