"""5G/6G FR2 mmWave UPA phased-array beamforming and multi-path channel physics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from .city_twin import Box3D, MumbaiCityTwin


SPEED_OF_LIGHT = 2.99792458e8
BOLTZMANN_K = 1.380649e-23


@dataclass(frozen=True)
class ReflectionPath:
    """First-order specular reflection path off a building facade."""

    building_name: str
    reflection_point: np.ndarray
    total_distance_m: float
    reflection_loss_db: float
    departure_az_rad: float
    departure_el_rad: float
    is_clear: bool


@dataclass(frozen=True)
class ChannelResult:
    """Instantaneous RF performance metrics for a selected beam."""

    beam_idx: int
    beam_az_deg: float
    beam_el_deg: float
    rx_power_dbm: float
    sinr_db: float
    throughput_gbps: float
    array_gain_dbi: float
    los_blocked: bool
    los_blockers: List[str]
    active_mode: str  # "LoS", "NLoS-Reflection", or "Outage/Penetration"
    best_reflection_point: Optional[np.ndarray]
    best_reflection_building: Optional[str]


def direction_to_az_el(origin: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    """Compute azimuth (relative to +Y boresight in [-pi, pi]) and elevation (rad).

    gNB antenna array faces +Y across the urban street canyon:
      - azimuth = atan2(dx, dy) so 0 deg points straight along +Y, +90 deg is +X (East), -90 deg is -X (West).
      - elevation = atan2(dz, sqrt(dx^2 + dy^2)) so negative elevation tilts downward toward street level.
    """
    vec = target - origin
    dx, dy, dz = float(vec[0]), float(vec[1]), float(vec[2])
    horiz = float(np.hypot(dx, dy)) + 1e-9
    az = float(np.arctan2(dx, dy))
    el = float(np.arctan2(dz, horiz))
    return az, el


class BeamCodebook:
    """3D Uniform Planar Array (UPA) DFT-style beam codebook."""

    def __init__(
        self,
        azimuth_deg: Tuple[float, ...] = (-66.0, -54.0, -42.0, -30.0, -18.0, -6.0, 6.0, 18.0, 30.0, 42.0, 54.0, 66.0),
        elevation_deg: Tuple[float, ...] = (-34.0, -18.0, -6.0),
    ) -> None:
        self.azimuth_deg = azimuth_deg
        self.elevation_deg = elevation_deg
        self.beams_deg: List[Tuple[float, float]] = [
            (az, el) for el in elevation_deg for az in azimuth_deg
        ]
        self.beams_rad = np.deg2rad(np.array(self.beams_deg, dtype=np.float64))

    @property
    def num_beams(self) -> int:
        return len(self.beams_deg)

    def get_angles_deg(self, beam_idx: int) -> Tuple[float, float]:
        return self.beams_deg[beam_idx]

    def get_angles_rad(self, beam_idx: int) -> Tuple[float, float]:
        return float(self.beams_rad[beam_idx, 0]), float(self.beams_rad[beam_idx, 1])

    def nearest_beam_idx(self, az_rad: float, el_rad: float) -> int:
        """Return index of codebook beam closest in angular space."""
        az_deg = np.rad2deg(az_rad)
        el_deg = np.rad2deg(el_rad)
        diffs = (self.beams_deg_array() - np.array([az_deg, el_deg])) ** 2
        # Weight elevation slightly higher since vertical beamwidth can miss canyon floors
        dist = diffs[:, 0] + 1.5 * diffs[:, 1]
        return int(np.argmin(dist))

    def beams_deg_array(self) -> np.ndarray:
        return np.array(self.beams_deg, dtype=np.float64)


class MmWaveChannelModel:
    """Physics-based 28 GHz FR2 urban canyon channel with UPA array gain and 1-bounce reflections."""

    def __init__(
        self,
        carrier_freq_hz: float = 28e9,
        bandwidth_hz: float = 400e6,
        tx_power_dbm: float = 31.0,
        n_ant_h: int = 8,
        n_ant_v: int = 8,
        noise_figure_db: float = 7.0,
        codebook: Optional[BeamCodebook] = None,
    ) -> None:
        self.fc = carrier_freq_hz
        self.wavelength = SPEED_OF_LIGHT / carrier_freq_hz
        self.bandwidth_hz = bandwidth_hz
        self.tx_power_dbm = tx_power_dbm
        self.n_ant_h = n_ant_h
        self.n_ant_v = n_ant_v
        self.n_ant_total = n_ant_h * n_ant_v
        self.codebook = codebook or BeamCodebook()

        # Thermal noise in dBm: -174 dBm/Hz + 10*log10(BW) + NF
        noise_w = BOLTZMANN_K * 290.0 * bandwidth_hz
        self.noise_floor_dbm = 10.0 * np.log10(noise_w * 1e3) + noise_figure_db
        # Background co-channel urban clutter/interference power (dBm)
        self.interference_dbm = -89.0
        # Precompute codebook steering vectors (num_beams, n_ant_total) for fast lookup
        self._codebook_w = np.stack(
            [
                self.upa_steering_vector(float(az), float(el))
                for az, el in self.codebook.beams_rad
            ],
            axis=0,
        )

    def upa_steering_vector(self, az_rad: float, el_rad: float) -> np.ndarray:
        """Compute normalized 2D UPA steering vector for (azimuth, elevation).

        Array lies in the X-Z plane facing +Y, with half-wavelength element spacing (d = lambda/2).
        """
        # Direction cosines along X (horizontal) and Z (vertical)
        u_x = np.cos(el_rad) * np.sin(az_rad)
        u_z = np.sin(el_rad)

        h_idx = np.arange(self.n_ant_h, dtype=np.float64)
        v_idx = np.arange(self.n_ant_v, dtype=np.float64)

        a_h = np.exp(1j * np.pi * h_idx * u_x) / np.sqrt(self.n_ant_h)
        a_v = np.exp(1j * np.pi * v_idx * u_z) / np.sqrt(self.n_ant_v)
        return np.kron(a_v, a_h)

    def array_gain_linear(
        self,
        target_az_rad: float,
        target_el_rad: float,
        beam_az_rad: float,
        beam_el_rad: float,
        beam_idx: Optional[int] = None,
    ) -> float:
        """Compute directional UPA beamforming gain (linear scale, max = N_ant)."""
        # Back-lobe attenuation if target is behind array (|az| > 90 deg)
        if abs(target_az_rad) > (0.5 * np.pi):
            return 0.05
        a_target = self.upa_steering_vector(target_az_rad, target_el_rad)
        w_beam = (
            self._codebook_w[beam_idx]
            if beam_idx is not None
            else self.upa_steering_vector(beam_az_rad, beam_el_rad)
        )
        # Element pattern (3GPP TR 38.901 cosine rolloff) * array factor squared
        elem_pattern = max(0.1, float(np.cos(target_az_rad) * np.cos(target_el_rad)))
        af_sq = float(np.abs(np.vdot(w_beam, a_target)) ** 2)
        return self.n_ant_total * elem_pattern * af_sq

    def free_space_path_loss_db(self, distance_m: float) -> float:
        d = max(distance_m, 1.0)
        return float(20.0 * np.log10(4.0 * np.pi * d / self.wavelength))

    def find_first_order_reflections(self, twin: MumbaiCityTwin) -> List[ReflectionPath]:
        """Compute valid 1-bounce specular reflections off vertical skyscraper facades.

        Uses the image-source method across X-facing and Y-facing building planes.
        """
        gnb = twin.gnb_position
        ue = twin.ue_position
        paths: List[ReflectionPath] = []

        for b in twin.buildings:
            if b.z_max < 25.0:
                continue  # Ignore low piers as primary specular reflectors

            # Candidate vertical planes: (plane_coord, axis_idx, u_range_min, u_range_max, normal_sign)
            # Plane normal must face into the street canyon toward both gNB and UE
            planes = [
                ("y", b.y_min, (b.x_min, b.x_max), -1.0),  # South-facing facade
                ("y", b.y_max, (b.x_min, b.x_max), 1.0),   # North-facing facade
                ("x", b.x_min, (b.y_min, b.y_max), -1.0),  # West-facing facade
                ("x", b.x_max, (b.y_min, b.y_max), 1.0),   # East-facing facade
            ]

            for axis, coord, span, n_sign in planes:
                ax_i = 0 if axis == "x" else 1
                other_i = 1 - ax_i

                # Both gNB and UE must be on the reflecting side of the plane
                if (gnb[ax_i] - coord) * n_sign <= 0.5 or (ue[ax_i] - coord) * n_sign <= 0.5:
                    continue

                # Mirror gNB across the plane
                gnb_img = gnb.copy()
                gnb_img[ax_i] = 2.0 * coord - gnb[ax_i]

                denom = ue[ax_i] - gnb_img[ax_i]
                if abs(denom) < 1e-6:
                    continue
                t = (coord - gnb_img[ax_i]) / denom
                if not (0.01 < t < 0.99):
                    continue

                hit_pt = gnb_img + t * (ue - gnb_img)
                # Check if hit point lies within building facade width and height
                if not (span[0] + 0.5 <= hit_pt[other_i] <= span[1] - 0.5):
                    continue
                if not (b.z_min + 1.0 <= hit_pt[2] <= b.z_max - 1.0):
                    continue

                # Nudge reflection point slightly outside facade to avoid self-intersection
                nudge = np.zeros(3, dtype=np.float64)
                nudge[ax_i] = 0.15 * n_sign
                hit_ext = hit_pt + nudge

                blk1, att1, _ = twin.trace_segment(gnb, hit_ext, ignore_names=(b.name,))
                blk2, att2, _ = twin.trace_segment(hit_ext, ue, ignore_names=(b.name,))
                is_clear = not (blk1 or blk2)

                d_tot = float(np.linalg.norm(hit_pt - gnb) + np.linalg.norm(ue - hit_pt))
                refl_loss_db = -20.0 * np.log10(max(b.reflectivity, 0.1)) + att1 + att2
                az, el = direction_to_az_el(gnb, hit_pt)

                paths.append(
                    ReflectionPath(
                        building_name=b.name,
                        reflection_point=hit_pt,
                        total_distance_m=d_tot,
                        reflection_loss_db=float(refl_loss_db),
                        departure_az_rad=az,
                        departure_el_rad=el,
                        is_clear=is_clear,
                    )
                )

        return paths

    def evaluate_beam(
        self,
        twin: MumbaiCityTwin,
        beam_idx: int,
        rng: Optional[np.random.Generator] = None,
        cached_reflections: Optional[List[ReflectionPath]] = None,
    ) -> ChannelResult:
        """Compute received power, SINR, and Gbps throughput for a chosen codebook beam."""
        beam_az_rad, beam_el_rad = self.codebook.get_angles_rad(beam_idx)
        beam_az_deg, beam_el_deg = self.codebook.get_angles_deg(beam_idx)

        # 1. Direct path (LoS or obstructed)
        d_los = float(np.linalg.norm(twin.ue_position - twin.gnb_position))
        los_az, los_el = direction_to_az_el(twin.gnb_position, twin.ue_position)
        los_blocked, los_atten_db, blockers = twin.trace_segment(twin.gnb_position, twin.ue_position)

        g_los = self.array_gain_linear(los_az, los_el, beam_az_rad, beam_el_rad, beam_idx=beam_idx)
        g_los_dbi = 10.0 * np.log10(max(g_los, 1e-6))
        fspl_los_db = self.free_space_path_loss_db(d_los)

        # Small-scale Rician / Rayleigh fading
        if rng is not None:
            fading_db = float(rng.normal(0.0, 0.8 if not los_blocked else 1.8))
        else:
            fading_db = 0.0

        rx_los_dbm = self.tx_power_dbm + g_los_dbi - fspl_los_db - los_atten_db + fading_db

        # 2. First-order specular reflection paths off skyscraper facades
        refl_paths = (
            cached_reflections
            if cached_reflections is not None
            else self.find_first_order_reflections(twin)
        )
        best_refl_dbm = -200.0
        best_refl_path: Optional[ReflectionPath] = None

        for rp in refl_paths:
            g_refl = self.array_gain_linear(
                rp.departure_az_rad, rp.departure_el_rad, beam_az_rad, beam_el_rad, beam_idx=beam_idx
            )
            g_refl_dbi = 10.0 * np.log10(max(g_refl, 1e-6))
            fspl_refl = self.free_space_path_loss_db(rp.total_distance_m)
            rx_r = self.tx_power_dbm + g_refl_dbi - fspl_refl - rp.reflection_loss_db + 0.5 * fading_db
            if rx_r > best_refl_dbm:
                best_refl_dbm = rx_r
                best_refl_path = rp

        # Combine direct and reflected power non-coherently
        p_los_mw = 10.0 ** (rx_los_dbm / 10.0)
        p_refl_mw = 10.0 ** (best_refl_dbm / 10.0) if best_refl_path is not None else 0.0
        total_rx_mw = p_los_mw + p_refl_mw
        rx_power_dbm = float(10.0 * np.log10(max(total_rx_mw, 1e-20)))

        # SINR calculation against thermal noise + urban interference
        noise_plus_intf_mw = (10.0 ** (self.noise_floor_dbm / 10.0)) + (
            10.0 ** (self.interference_dbm / 10.0)
        )
        sinr_linear = total_rx_mw / noise_plus_intf_mw
        sinr_db = float(10.0 * np.log10(max(sinr_linear, 1e-12)))

        # Truncated Shannon throughput (realistic 5G NR 256-QAM cap at ~7.5 bps/Hz -> ~3.0 Gbps @ 400 MHz)
        se = min(7.5, float(np.log2(1.0 + sinr_linear)))
        throughput_gbps = (self.bandwidth_hz * se) / 1e9

        if not los_blocked and p_los_mw >= p_refl_mw:
            active_mode = "LoS"
        elif best_refl_path is not None and p_refl_mw > p_los_mw and sinr_db > 0.0:
            active_mode = "NLoS-Reflection"
        else:
            active_mode = "Blocked/Outage"

        return ChannelResult(
            beam_idx=beam_idx,
            beam_az_deg=beam_az_deg,
            beam_el_deg=beam_el_deg,
            rx_power_dbm=rx_power_dbm,
            sinr_db=sinr_db,
            throughput_gbps=throughput_gbps,
            array_gain_dbi=g_los_dbi,
            los_blocked=los_blocked,
            los_blockers=blockers,
            active_mode=active_mode,
            best_reflection_point=best_refl_path.reflection_point if best_refl_path else None,
            best_reflection_building=best_refl_path.building_name if best_refl_path else None,
        )
