"""GO2 Robot Connection Manager.

Handles DDS channel initialization and provides the base connection
for all other GO2 modules.
"""

import logging
from typing import Optional

from unitree_sdk2py.core.channel import ChannelFactoryInitialize

logger = logging.getLogger(__name__)


class GO2Connection:
    """Manages the connection to a Unitree GO2 robot via DDS."""

    def __init__(self, network_interface: Optional[str] = None):
        """Initialize connection to GO2.

        Args:
            network_interface: Network interface name (e.g., "eth0", "enp2s0").
                If None, uses default interface.
        """
        self._interface = network_interface
        self._initialized = False

    def connect(self) -> None:
        """Establish DDS channel connection to the robot."""
        if self._initialized:
            logger.warning("Connection already initialized")
            return

        if self._interface:
            ChannelFactoryInitialize(0, self._interface)
            logger.info("Connected via interface: %s", self._interface)
        else:
            ChannelFactoryInitialize(0)
            logger.info("Connected via default interface")

        self._initialized = True

    @property
    def is_connected(self) -> bool:
        return self._initialized

    def ensure_connected(self) -> None:
        """Ensure connection is established, raise if not."""
        if not self._initialized:
            raise RuntimeError(
                "Not connected to GO2. Call connect() first."
            )
