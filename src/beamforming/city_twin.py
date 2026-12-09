"""3D Mumbai-inspired urban canyon Digital Twin with buildings, moving traffic, and UEs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class Box3D:
    """Axis-aligned 3D bounding box representing a building or vehicle."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    kind: str = "building"  # "building" or "vehicle"
    attenuation_db: float = 24.0
    reflectivity: float = 0.72  # Specular reflection amplitude factor for glass/concrete

    @property
    def center(self) -> np.ndarray:
        return np.array(
            [
                0.5 * (self.x_min + self.x_max),
                0.5 * (self.y_min + self.y_max),
                0.5 * (self.z_min + self.z_max),
            ],
            dtype=np.float64,
        )

    @property
    def size(self) -> np.ndarray:
        return np.array(
            [
                self.x_max - self.x_min,
                self.y_max - self.y_min,
                self.z_max - self.z_min,
            ],
            dtype=np.float64,
        )


@dataclass
class VehicleState:
    """Dynamic vehicle moving along an urban lane."""

    vehicle_id: str
    kind: str  # "bus", "truck", "car"
    position: np.ndarray  # (x, y, z_center)
    velocity: np.ndarray  # (vx, vy, 0)
    dimensions: np.ndarray  # (length_x, width_y, height_z)
    attenuation_db: float
    lane_axis: str  # "x" or "y"
    bounds_min: float
    bounds_max: float

    def to_box(self) -> Box3D:
        hx, hy, hz = 0.5 * self.dimensions
        return Box3D(
            name=self.vehicle_id,
            x_min=float(self.position[0] - hx),
            x_max=float(self.position[0] + hx),
            y_min=float(self.position[1] - hy),
            y_max=float(self.position[1] + hy),
            z_min=float(self.position[2] - hz),
            z_max=float(self.position[2] + hz),
            kind="vehicle",
            attenuation_db=self.attenuation_db,
            reflectivity=0.35,
        )


def ray_intersects_box(
    origin: np.ndarray,
    target: np.ndarray,
    box: Box3D,
    eps: float = 1e-9,
) -> Optional[float]:
    """Exact 3D slab ray-segment vs AABB intersection test.

    Returns the normalized hit parameter t in (0, 1) if the segment [origin, target]
    intersects `box`, or None if there is no intersection along the segment.
    """
    direction = target - origin
    b_min = np.array([box.x_min, box.y_min, box.z_min], dtype=np.float64)
    b_max = np.array([box.x_max, box.y_max, box.z_max], dtype=np.float64)

    t_min = 0.0
    t_max = 1.0

    for axis in range(3):
        d = direction[axis]
        if abs(d) < eps:
            if origin[axis] < b_min[axis] or origin[axis] > b_max[axis]:
                return None
        else:
            inv_d = 1.0 / d
            t1 = (b_min[axis] - origin[axis]) * inv_d
            t2 = (b_max[axis] - origin[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None

    if 0.0 < t_min < 1.0:
        return float(t_min)
    return None


def point_to_segment_distance(
    point: np.ndarray,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
) -> float:
    """Compute shortest 3D Euclidean distance from `point` to segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(point - seg_a))
    t = float(np.clip(np.dot(point - seg_a, ab) / denom, 0.0, 1.0))
    proj = seg_a + t * ab
    return float(np.linalg.norm(point - proj))


class MumbaiCityTwin:
    """3D Digital Twin of a Mumbai-inspired urban canyon (BKC / Nariman Point).

    Coordinate frame (meters):
      - X: [-75, 75] East-West main arterial avenue (y in [-10, 10])
      - Y: [-65, 65] North-South cross corridor (x in [-9, 9])
      - Z: [0, 110] Vertical elevation
      - gNB 5G/6G Base Station mounted on a mid-rise rooftop at (0, -24, 24)
        facing across the street canyon (+Y).
    """

    def __init__(self, dt: float = 0.25, seed: int = 42) -> None:
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.gnb_position = np.array([0.0, -24.0, 24.0], dtype=np.float64)

        self.buildings: List[Box3D] = self._build_mumbai_skyline()
        self.vehicles: List[VehicleState] = []
        self.ue_position = np.array([-45.0, -6.5, 1.6], dtype=np.float64)
        self.ue_velocity = np.array([6.0, 0.0, 0.0], dtype=np.float64)
        self._ue_waypoints: List[np.ndarray] = []
        self._ue_wp_idx: int = 0
        self._ue_speed: float = 6.0
        self.step_count: int = 0

        self.reset(seed=seed)

    @staticmethod
    def _build_mumbai_skyline() -> List[Box3D]:
        """Construct concrete & glass skyscrapers forming street canyons and NLoS reflectors."""
        return [
            # Southern flank (behind/beside gNB, acts as rear/side canyon walls)
            Box3D("BKC_Tower_SW", -62.0, -22.0, -55.0, -14.0, 0.0, 62.0, "building", 42.0, 0.80),
            Box3D("gNB_Podium_Base", -12.0, 12.0, -48.0, -24.0, 0.0, 24.0, "building", 42.0, 0.65),
            Box3D("BKC_Tower_SE", 22.0, 62.0, -55.0, -14.0, 0.0, 58.0, "building", 42.0, 0.80),
            # Northern flank (across the avenue: skyscrapers + reflective glass facades at y=14)
            Box3D("Maker_Maxity_NW", -64.0, -30.0, 14.0, 54.0, 0.0, 82.0, "building", 44.0, 0.86),
            Box3D("One_BKC_North", -14.0, 14.0, 15.0, 52.0, 0.0, 92.0, "building", 44.0, 0.90),
            Box3D("Jio_World_NE", 28.0, 64.0, 14.0, 56.0, 0.0, 74.0, "building", 44.0, 0.86),
            # Mid-block occlusion pillars / skywalk piers near street corners (create sharp LoS drops)
            Box3D("Metro_Pier_West", -26.0, -17.0, -18.0, -12.0, 0.0, 16.0, "building", 38.0, 0.60),
            Box3D("Metro_Pier_East", 17.0, 26.0, -18.0, -12.0, 0.0, 16.0, "building", 38.0, 0.60),
            # Cross-street corner towers (create canyon bounce opportunities when UE turns north)
            Box3D("Nariman_Annex_NW", -27.0, -13.0, 24.0, 56.0, 0.0, 48.0, "building", 42.0, 0.84),
            Box3D("Nariman_Annex_NE", 13.0, 27.0, 24.0, 56.0, 0.0, 52.0, "building", 42.0, 0.84),
        ]

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset UE trajectory and dynamic urban traffic."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0

        # Spawn diverse urban traffic (BEST double-decker buses, trucks, taxis)
        self.vehicles = self._spawn_traffic()

        # Sample one of 3 realistic Mumbai commuter/UE trajectories
        mode = int(self.rng.integers(0, 3))
        if mode == 0:
            # Eastbound commute along main arterial avenue (passes behind Metro piers & buses)
            y_lane = float(self.rng.choice([-4.5, 4.5]))
            self._ue_waypoints = [
                np.array([-58.0, y_lane, 1.6]),
                np.array([58.0, y_lane, 1.6]),
                np.array([58.0, -y_lane, 1.6]),
                np.array([-58.0, -y_lane, 1.6]),
            ]
            self._ue_speed = float(self.rng.uniform(5.5, 9.5))
        elif mode == 1:
            # Westbound turn into the North cross-canyon (transitions deep into NLoS behind towers)
            self._ue_waypoints = [
                np.array([50.0, -2.5, 1.6]),
                np.array([0.0, -2.5, 1.6]),
                np.array([0.0, 42.0, 1.6]),
                np.array([-42.0, 42.0, 1.6]),
            ]
            self._ue_speed = float(self.rng.uniform(4.5, 7.5))
        else:
            # Pedestrian + e-rickshaw loop around central intersection & pier shadows
            self._ue_waypoints = [
                np.array([-36.0, 6.5, 1.6]),
                np.array([36.0, 6.5, 1.6]),
                np.array([36.0, -6.5, 1.6]),
                np.array([-36.0, -6.5, 1.6]),
            ]
            self._ue_speed = float(self.rng.uniform(3.5, 6.5))

        self.ue_position = self._ue_waypoints[0].copy()
        self._ue_wp_idx = 1
        self._update_ue_velocity()

    def _spawn_traffic(self) -> List[VehicleState]:
        """Create moving buses, trucks, and cars across East-West and North-South lanes."""
        specs = [
            # (id, kind, lane_y/x, axis, dir_sign, speed, dims, atten_db)
            ("BEST_Bus_1", "bus", -7.0, "x", 1.0, 8.5, np.array([11.0, 2.7, 4.6]), 25.0),
            ("BEST_Bus_2", "bus", 7.0, "x", -1.0, 7.8, np.array([11.0, 2.7, 4.6]), 25.0),
            ("Freight_Truck_1", "truck", -2.5, "x", 1.0, 9.5, np.array([9.0, 2.6, 4.0]), 22.0),
            ("Freight_Truck_2", "truck", 2.5, "x", -1.0, 10.2, np.array([8.5, 2.6, 3.8]), 22.0),
            ("KaaliPeeli_Taxi_1", "car", -6.5, "x", 1.0, 12.0, np.array([4.4, 1.9, 1.6]), 10.0),
            ("KaaliPeeli_Taxi_2", "car", 6.5, "x", -1.0, 11.5, np.array([4.4, 1.9, 1.6]), 10.0),
            ("Cross_Bus_NS", "bus", 0.0, "y", 1.0, 7.0, np.array([2.7, 10.5, 4.5]), 24.0),
        ]

        vehicles: List[VehicleState] = []
        for vid, kind, lane_coord, axis, sign, base_speed, dims, atten in specs:
            speed = base_speed * float(self.rng.uniform(0.85, 1.15))
            if axis == "x":
                pos_x = float(self.rng.uniform(-60.0, 60.0))
                pos = np.array([pos_x, lane_coord, 0.5 * dims[2]], dtype=np.float64)
                vel = np.array([sign * speed, 0.0, 0.0], dtype=np.float64)
                b_min, b_max = -70.0, 70.0
            else:
                pos_y = float(self.rng.uniform(-12.0, 48.0))
                pos = np.array([lane_coord, pos_y, 0.5 * dims[2]], dtype=np.float64)
                vel = np.array([0.0, sign * speed, 0.0], dtype=np.float64)
                b_min, b_max = -12.0, 55.0

            vehicles.append(
                VehicleState(
                    vehicle_id=vid,
                    kind=kind,
                    position=pos,
                    velocity=vel,
                    dimensions=dims,
                    attenuation_db=atten,
                    lane_axis=axis,
                    bounds_min=b_min,
                    bounds_max=b_max,
                )
            )
        return vehicles

    def _update_ue_velocity(self) -> None:
        target = self._ue_waypoints[self._ue_wp_idx]
        diff = target - self.ue_position
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            self.ue_velocity = np.zeros(3, dtype=np.float64)
        else:
            self.ue_velocity = (diff / dist) * self._ue_speed

    def step(self) -> None:
        """Advance traffic and UE positions by `self.dt` seconds."""
        self.step_count += 1

        # Advance vehicles with wrap-around on street corridors
        for v in self.vehicles:
            v.position = v.position + v.velocity * self.dt
            idx = 0 if v.lane_axis == "x" else 1
            if v.position[idx] > v.bounds_max:
                v.position[idx] = v.bounds_min
            elif v.position[idx] < v.bounds_min:
                v.position[idx] = v.bounds_max

        # Advance UE along waypoints
        target = self._ue_waypoints[self._ue_wp_idx]
        diff = target - self.ue_position
        dist = float(np.linalg.norm(diff))
        step_dist = self._ue_speed * self.dt
        if dist <= step_dist:
            self.ue_position = target.copy()
            self._ue_wp_idx = (self._ue_wp_idx + 1) % len(self._ue_waypoints)
        else:
            self.ue_position = self.ue_position + (diff / dist) * step_dist
        self._update_ue_velocity()

    def get_all_obstacles(self) -> List[Box3D]:
        """Return all static buildings and current moving vehicle bounding boxes."""
        return self.buildings + [v.to_box() for v in self.vehicles]

    def trace_segment(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        ignore_names: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[bool, float, List[str]]:
        """Check ray segment [origin, target] against all 3D obstacles.

        Returns:
            (is_blocked, total_attenuation_db, blocking_names)
        """
        total_atten = 0.0
        blockers: List[str] = []
        ignore = set(ignore_names) if ignore_names else set()

        for box in self.get_all_obstacles():
            if box.name in ignore:
                continue
            hit = ray_intersects_box(origin, target, box)
            if hit is not None:
                total_atten += box.attenuation_db
                blockers.append(box.name)

        return (len(blockers) > 0, min(total_atten, 60.0), blockers)

    def nearest_vehicle_clearance(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """Find nearest moving vehicle to the LoS ray [gNB -> UE].

        Returns:
            (clearance_m, rel_pos_to_ue, vehicle_velocity)
        """
        best_dist = 999.0
        best_rel = np.zeros(3, dtype=np.float64)
        best_vel = np.zeros(3, dtype=np.float64)
        for v in self.vehicles:
            d = point_to_segment_distance(v.position, self.gnb_position, self.ue_position)
            effective_clearance = d - 0.5 * float(np.max(v.dimensions[:2]))
            if effective_clearance < best_dist:
                best_dist = effective_clearance
                best_rel = v.position - self.ue_position
                best_vel = v.velocity
        return float(best_dist), best_rel, best_vel

    def to_static_scene_dict(self) -> dict:
        """Serialize static urban geometry for the 3D WebGL Digital Twin."""
        return {
            "gnb_position": self.gnb_position.tolist(),
            "buildings": [
                {
                    "name": b.name,
                    "x_min": b.x_min,
                    "x_max": b.x_max,
                    "y_min": b.y_min,
                    "y_max": b.y_max,
                    "z_min": b.z_min,
                    "z_max": b.z_max,
                    "reflectivity": b.reflectivity,
                }
                for b in self.buildings
            ],
        }
