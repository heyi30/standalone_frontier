"""Scene-specific evaluation data loader for simulator episodes.

Loads the social-zone JSON and reference-task-trajectory JSON that correspond
to the currently loaded simulator scene, then exposes them through a single
class so callers do not need to know the dataset layout.

Example usage:

    from i2o2i_nav.sim.evaluater import SceneEvaluator

    evaluator = SceneEvaluator(usd_path="assets/scenes/chagee_cut0_with_collision.usdc")
    zones = evaluator.social_zones
    refs = evaluator.reference_tasks
    task = evaluator.get_reference_task("chagee_door", "chagee_counter")
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from i2o2i_nav.recording.evaluater import (
    ReferenceTask,
    SocialZone,
    load_reference_tasks,
    load_social_zones,
    point_in_polygon,
    social_score_at,
)


class SceneEvaluator:
    """Load and expose per-scene evaluation data.

    The evaluator resolves the scene name from a USD path or an explicit
    ``scene_name`` and then looks for the following files (in order):

    1. ``<dataset_root>/<scene_name>/<scene_name>_social.json``
    2. ``<dataset_root>/<scene_name>/social.json``
    3. ``<dataset_root>/chagee/chagee_social.json`` (fallback)

    and similarly for ``task_point_traj.json``.

    Args:
        usd_path: Path to the loaded USD scene. Used to derive the scene name
            when ``scene_name`` is not provided.
        scene_name: Explicit scene name. If provided, overrides derivation from
            ``usd_path``.
        dataset_root: Root directory containing per-scene evaluation datasets.
            Defaults to ``dataset`` under the project root.

    Raises:
        ValueError: If neither ``usd_path`` nor ``scene_name`` is provided.
        FileNotFoundError: If no social or task-trajectory file can be found.
    """

    def __init__(
        self,
        usd_path: Optional[Union[str, Path]] = None,
        scene_name: Optional[str] = None,
        dataset_root: Union[str, Path] = "dataset",
    ):
        if usd_path is None and scene_name is None:
            raise ValueError("Either usd_path or scene_name must be provided")

        self.dataset_root = Path(dataset_root).resolve()
        self.scene_name = self._resolve_scene_name(usd_path, scene_name)
        self.scene_dir = self.dataset_root / self.scene_name

        self.social_path = self._resolve_data_path(
            self.scene_name,
            suffixes=("_social.json", "social.json"),
            fallback="chagee/chagee_social.json",
        )
        self.task_traj_path = self._resolve_data_path(
            self.scene_name,
            suffixes=("_task_point_traj.json", "task_point_traj.json"),
            fallback="chagee/chagee_task_point_traj.json",
        )

        self.social_zones: List[SocialZone] = load_social_zones(self.social_path)
        self.reference_tasks: Dict[Tuple[str, str], ReferenceTask] = load_reference_tasks(
            self.task_traj_path
        )

    def _resolve_scene_name(
        self,
        usd_path: Optional[Union[str, Path]],
        scene_name: Optional[str],
    ) -> str:
        """Return the effective scene name."""
        if scene_name is not None:
            return scene_name.strip()

        path = Path(usd_path)
        name = path.stem
        # Strip common suffixes added by export/collision variants.
        for suffix in ("_with_collision", "_north", "_south", "_east", "_west"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        return name

    def _resolve_data_path(
        self,
        scene_name: str,
        suffixes: Tuple[str, ...],
        fallback: str,
    ) -> Path:
        """Find the best-matching JSON file for the scene."""
        candidates: List[Path] = []
        for suffix in suffixes:
            candidates.append(self.scene_dir / f"{scene_name}{suffix}")
        # Also allow bare filenames like ``social.json`` inside the scene dir.
        bare_name = suffixes[-1].lstrip("_")
        if bare_name:
            candidates.append(self.scene_dir / bare_name)

        for candidate in candidates:
            if candidate.exists():
                return candidate

        fallback_path = self.dataset_root / fallback
        if fallback_path.exists():
            return fallback_path

        raise FileNotFoundError(
            f"Could not find evaluation data for scene '{scene_name}'. "
            f"Tried: {', '.join(str(c) for c in candidates)} and {fallback_path}"
        )

    def get_reference_task(
        self,
        start_name: str,
        goal_name: str,
    ) -> Optional[ReferenceTask]:
        """Return the reference task for a ``(start, goal)`` pair, if any."""
        return self.reference_tasks.get((start_name, goal_name))

    def social_score_at(self, x: float, y: float) -> float:
        """Return the maximum social score at ``(x, y)``."""
        return social_score_at(x, y, self.social_zones)

    def is_indoor(self, x: float, y: float) -> bool:
        """Return True if ``(x, y)`` lies inside any zone marked ``indoor``."""
        for zone in self.social_zones:
            if zone.location == "indoor" and point_in_polygon(x, y, zone.polygon):
                return True
        return False

    def to_dict(self) -> Dict[str, object]:
        """Return a summary dict for logging/debugging."""
        return {
            "scene_name": self.scene_name,
            "dataset_root": str(self.dataset_root),
            "social_path": str(self.social_path),
            "task_traj_path": str(self.task_traj_path),
            "social_zone_count": len(self.social_zones),
            "reference_task_count": len(self.reference_tasks),
        }
