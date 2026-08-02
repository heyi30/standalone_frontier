"""Small Isaac Sim application wrapper for loading USD scenes.

This module is intentionally lightweight and self-contained so I2O2I does not
need to import helper modules from external NavAgent repositories for basic
scene viewing or camera-based simulation.

Important: instantiate :class:`IsaacSimApp` before importing other ``omni.*``
modules. Isaac Sim initializes its Python extension environment inside
``SimulationApp``.
"""

from __future__ import annotations

import os
import sys

from i2o2i_nav.common.logging import get_logger

logger = get_logger("sim.isaac.app")


class IsaacSimApp:
    """Load a USD scene and manage the Isaac Sim lifecycle."""

    def __init__(
        self,
        usd_path: str,
        headless: bool = False,
        physics_dt: float = 0.005,
        rendering_dt: float = 0.02,
        gpu_id: int = 2,
        auto_reset: bool = True,
    ) -> None:
        usd_path = os.path.abspath(os.path.expanduser(usd_path))
        if not os.path.isfile(usd_path):
            logger.error(f"USD file not found: {usd_path}")
            raise FileNotFoundError(usd_path)

        logger.info(f"Loading scene: {usd_path}")

        from isaacsim import SimulationApp

        self.app = SimulationApp(
            {
                "headless": headless,
                "multi_gpu": False,
                "active_gpu": gpu_id,
            }
        )

        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import open_stage

        open_stage(usd_path)
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=rendering_dt,
        )
        self.physics_dt = float(physics_dt)
        if auto_reset:
            self.world.reset()
        logger.info("Scene loaded.")

    @property
    def stage(self):
        import omni.usd

        return omni.usd.get_context().get_stage()

    def reset(self) -> None:
        self.world.reset()

    def play(self) -> None:
        self.world.play()

    def add_physics_callback(self, name: str, callback) -> None:
        self.world.add_physics_callback(name, callback_fn=callback)

    def step(self, render: bool = True) -> None:
        self.world.step(render=render)

    def step_for(self, duration_s: float) -> None:
        steps = max(1, int(round(float(duration_s) / max(self.physics_dt, 1e-6))))
        for index in range(steps):
            self.step(render=index == steps - 1)

    @property
    def is_running(self) -> bool:
        return self.app.is_running()

    def close(self) -> None:
        self.app.close()
        logger.info("Simulation closed.")
