"""Vectorized NumPy + Pillow sand-particle simulation for ZENO's pure-black voice UI."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class _BehaviorTarget:
    """Target dynamics for a given assistant state (smoothly interpolated each frame)."""

    radius_scale: float
    flow_speed: float
    swirl: float
    spring_k: float
    repulsion: float
    wave_amp: float
    jitter: float
    brightness: float


_STATE_TARGETS: dict[str, _BehaviorTarget] = {
    "IDLE": _BehaviorTarget(
        radius_scale=0.96,
        flow_speed=0.22,
        swirl=0.04,
        spring_k=1.8,
        repulsion=0.9,
        wave_amp=0.05,
        jitter=0.02,
        brightness=0.80,
    ),
    "INITIALIZING": _BehaviorTarget(
        radius_scale=0.82,
        flow_speed=0.35,
        swirl=0.12,
        spring_k=2.6,
        repulsion=0.75,
        wave_amp=0.06,
        jitter=0.02,
        brightness=0.72,
    ),
    "LISTENING": _BehaviorTarget(
        radius_scale=1.00,
        flow_speed=0.32,
        swirl=0.06,
        spring_k=2.1,
        repulsion=1.0,
        wave_amp=0.07,
        jitter=0.03,
        brightness=0.92,
    ),
    "HEARING": _BehaviorTarget(
        radius_scale=1.06,
        flow_speed=0.52,
        swirl=0.09,
        spring_k=2.0,
        repulsion=1.25,
        wave_amp=0.14,
        jitter=0.05,
        brightness=1.04,
    ),
    "THINKING": _BehaviorTarget(
        radius_scale=0.72,
        flow_speed=0.88,
        swirl=0.34,
        spring_k=4.1,
        repulsion=0.62,
        wave_amp=0.11,
        jitter=0.035,
        brightness=1.08,
    ),
    "SPEAKING": _BehaviorTarget(
        radius_scale=1.08,
        flow_speed=0.64,
        swirl=0.12,
        spring_k=2.3,
        repulsion=1.35,
        wave_amp=0.20,
        jitter=0.06,
        brightness=1.10,
    ),
    "ERROR": _BehaviorTarget(
        radius_scale=0.86,
        flow_speed=0.14,
        swirl=0.02,
        spring_k=1.6,
        repulsion=0.8,
        wave_amp=0.02,
        jitter=0.01,
        brightness=0.48,
    ),
}


def _normalize_state_key(status: str) -> str:
    lowered = status.strip().lower()
    if "listen" in lowered:
        return "LISTENING"
    if "hear" in lowered:
        return "HEARING"
    if "think" in lowered:
        return "THINKING"
    if "speak" in lowered:
        return "SPEAKING"
    if "init" in lowered:
        return "INITIALIZING"
    if "error" in lowered:
        return "ERROR"
    return "IDLE"


class SandParticleCloud:
    """Organic zero-gravity cloud of thousands of fine white/silver/grey sand grains.

    All simulation state is vectorized in NumPy float32 arrays and rendered to a
    greyscale-only pure-black (``#000000``) Pillow RGB image for fast single-blit display.
    """

    _GRID_X = 32
    _GRID_Y = 24

    def __init__(
        self,
        *,
        count: int = 2600,
        width: int = 680,
        height: int = 440,
        seed: int = 1337,
    ) -> None:
        self.count = max(400, min(4000, int(count)))
        self.width = max(240, int(width))
        self.height = max(180, int(height))
        self._rng = np.random.default_rng(seed)

        # Normalized cloud coordinates centered at (0, 0), roughly spanning [-1, 1].
        self._base_x, self._base_y, self._base_z = self._generate_organic_cloud(self.count)
        self._x = self._base_x.copy()
        self._y = self._base_y.copy()
        self._z = self._base_z.copy()
        self._vx = np.zeros(self.count, dtype=np.float32)
        self._vy = np.zeros(self.count, dtype=np.float32)
        self._vz = np.zeros(self.count, dtype=np.float32)

        # Per-grain visual identity: strictly white, silver, and varied shades of grey.
        self._phase = self._rng.uniform(0.0, 2.0 * math.pi, self.count).astype(np.float32)
        self._shimmer_rate = self._rng.uniform(0.4, 1.8, self.count).astype(np.float32)
        tone = self._rng.beta(2.1, 1.7, self.count).astype(np.float32)
        self._base_lum = (128.0 + tone * 127.0).astype(np.float32)

        # Size buckets: ~68% ultra-fine 1px, ~25% soft round 1.5px, ~7% slightly fuller micro-grains.
        u = self._rng.random(self.count)
        self._is_medium = (u >= 0.68) & (u < 0.93)
        self._is_large = u >= 0.93

        # Smoothed animation parameters
        init_t = _STATE_TARGETS["INITIALIZING"]
        self._radius_scale = init_t.radius_scale
        self._flow_speed = init_t.flow_speed
        self._swirl = init_t.swirl
        self._spring_k = init_t.spring_k
        self._repulsion = init_t.repulsion
        self._wave_amp = init_t.wave_amp
        self._jitter = init_t.jitter
        self._brightness = init_t.brightness
        self._audio_smooth = 0.0
        self._audio_impulse = 0.0
        self._prev_audio = 0.0
        self._time = 0.0
        self._wave_clock = 0.0

        self._build_vignette()

    def _generate_organic_cloud(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a dense, sculptural sand cloud (lush core + gentle organic outer drift)."""
        n_core = int(n * 0.64)
        n_mid = int(n * 0.26)
        n_wisp = n - n_core - n_mid

        # Dense organic central core (tightly packed fine sand).
        core_r = np.power(self._rng.random(n_core), 0.72) * 0.48
        core_theta = self._rng.uniform(0.0, 2.0 * math.pi, n_core)
        core_phi = np.arccos(self._rng.uniform(-1.0, 1.0, n_core))
        cx = core_r * np.sin(core_phi) * np.cos(core_theta) * 1.18
        cy = core_r * np.sin(core_phi) * np.sin(core_theta) * 0.88
        cz = core_r * np.cos(core_phi) * 0.95

        # Flowing mid-shell with very subtle organic asymmetry.
        mid_r = 0.30 + np.power(self._rng.random(n_mid), 0.95) * 0.38
        mid_theta = self._rng.uniform(0.0, 2.0 * math.pi, n_mid)
        mid_phi = np.arccos(self._rng.uniform(-1.0, 1.0, n_mid))
        lobe = 1.0 + 0.08 * np.sin(2.0 * mid_theta + 0.5) * np.sin(mid_phi)
        mx = mid_r * lobe * np.sin(mid_phi) * np.cos(mid_theta) * 1.20
        my = mid_r * lobe * np.sin(mid_phi) * np.sin(mid_theta) * 0.86
        mz = mid_r * lobe * np.cos(mid_phi) * 0.90

        # Delicate outer floating sand halo tightly tethered around the main cloud.
        wisp_theta = self._rng.uniform(0.0, 2.0 * math.pi, n_wisp)
        wisp_r = 0.46 + self._rng.random(n_wisp) * 0.34
        wisp_lift = self._rng.normal(0.0, 0.22, n_wisp)
        wx = wisp_r * np.cos(wisp_theta) * 1.22 + 0.05 * np.sin(3.0 * wisp_theta)
        wy = wisp_r * np.sin(wisp_theta) * 0.78 + wisp_lift * 0.36
        wz = self._rng.normal(0.0, 0.30, n_wisp)

        bx = np.concatenate([cx, mx, wx]).astype(np.float32)
        by = np.concatenate([cy, my, wy]).astype(np.float32)
        bz = np.concatenate([cz, mz, wz]).astype(np.float32)

        # Normalize centroid to exact origin
        bx -= bx.mean()
        by -= by.mean()
        bz -= bz.mean()
        return bx, by, bz

    def _build_vignette(self) -> None:
        """Precompute soft elliptical edge fade so the cloud melts cleanly into #000000."""
        yy = np.linspace(-1.0, 1.0, self.height, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)[None, :]
        dist = np.sqrt(xx * xx * 0.92 + yy * yy * 1.05)
        self._vignette = np.clip((1.06 - dist) / 0.42, 0.0, 1.0).astype(np.float32)

    def resize(self, width: int, height: int) -> None:
        """Update render buffer dimensions smoothly when the window resizes."""
        w = max(240, int(width))
        h = max(180, int(height))
        if w == self.width and h == self.height:
            return
        self.width = w
        self.height = h
        self._build_vignette()

    def _compute_local_repulsion(self) -> tuple[np.ndarray, np.ndarray]:
        """Smooth bilinearly interpolated density-gradient repulsion field.

        Avoids discrete grid banding/checkerboard artifacts while keeping nearby
        sand grains organically spaced in O(N) time.
        """
        gx, gy = self._GRID_X, self._GRID_Y
        span = 1.45
        fx = np.clip(((self._x + span) / (2.0 * span)) * (gx - 1), 1.0, gx - 2.001)
        fy = np.clip(((self._y + span) / (2.0 * span)) * (gy - 1), 1.0, gy - 2.001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        tx = fx - ix
        ty = fy - iy

        # Bilinear splat onto density grid (no hard cell-edge jumps).
        density = np.zeros((gy, gx), dtype=np.float32)
        np.add.at(density, (iy, ix), (1.0 - tx) * (1.0 - ty))
        np.add.at(density, (iy, ix + 1), tx * (1.0 - ty))
        np.add.at(density, (iy + 1, ix), (1.0 - tx) * ty)
        np.add.at(density, (iy + 1, ix + 1), tx * ty)

        # Multi-pass separable smoothing for fluid sand pressure gradient.
        d = density
        for _ in range(3):
            tmp = d.copy()
            tmp[1:-1, :] = (d[:-2, :] + d[1:-1, :] * 2.0 + d[2:, :]) * 0.25
            d = tmp.copy()
            d[:, 1:-1] = (tmp[:, :-2] + tmp[:, 1:-1] * 2.0 + tmp[:, 2:]) * 0.25

        # Smooth grid gradient + bilinear sample at exact particle coordinates.
        grad_gx = np.zeros_like(d)
        grad_gy = np.zeros_like(d)
        grad_gx[:, 1:-1] = (d[:, :-2] - d[:, 2:]) * 0.5
        grad_gy[1:-1, :] = (d[:-2, :] - d[2:, :]) * 0.5

        rep_x = (
            grad_gx[iy, ix] * (1.0 - tx) * (1.0 - ty)
            + grad_gx[iy, ix + 1] * tx * (1.0 - ty)
            + grad_gx[iy + 1, ix] * (1.0 - tx) * ty
            + grad_gx[iy + 1, ix + 1] * tx * ty
        )
        rep_y = (
            grad_gy[iy, ix] * (1.0 - tx) * (1.0 - ty)
            + grad_gy[iy, ix + 1] * tx * (1.0 - ty)
            + grad_gy[iy + 1, ix] * (1.0 - tx) * ty
            + grad_gy[iy + 1, ix + 1] * tx * ty
        )
        scale = 0.55 / max(1.0, float(self.count) / 140.0)
        return rep_x * scale, rep_y * scale

    def step(self, dt: float, *, status: str = "LISTENING", audio_level: float = 0.0) -> None:
        """Advance particle positions and smooth interpolation by ``dt`` seconds."""
        dt = max(0.004, min(0.05, float(dt)))
        state_key = _normalize_state_key(status)
        target = _STATE_TARGETS[state_key]

        # Smooth transition of visual state targets.
        lerp = 1.0 - math.exp(-3.4 * dt)
        self._radius_scale += (target.radius_scale - self._radius_scale) * lerp
        self._flow_speed += (target.flow_speed - self._flow_speed) * lerp
        self._swirl += (target.swirl - self._swirl) * lerp
        self._spring_k += (target.spring_k - self._spring_k) * lerp
        self._repulsion += (target.repulsion - self._repulsion) * lerp
        self._wave_amp += (target.wave_amp - self._wave_amp) * lerp
        self._jitter += (target.jitter - self._jitter) * lerp
        self._brightness += (target.brightness - self._brightness) * lerp

        # Smooth real audio amplitude (fast attack, graceful release).
        lvl = max(0.0, min(1.0, float(audio_level)))
        attack = 1.0 - math.exp(-16.0 * dt)
        release = 1.0 - math.exp(-5.5 * dt)
        rate = attack if lvl > self._audio_smooth else release
        self._audio_smooth += (lvl - self._audio_smooth) * rate

        # Capture real onset impulse when speech volume rises sharply.
        delta_audio = max(0.0, lvl - self._prev_audio)
        self._prev_audio = lvl
        self._audio_impulse = max(self._audio_impulse * math.exp(-7.0 * dt), delta_audio * 1.8)

        self._time += dt * self._flow_speed
        self._wave_clock += dt * (0.9 + self._audio_smooth * 2.2)

        t = self._time
        x, y, z = self._x, self._y, self._z
        r2 = x * x + y * y + z * z
        r = np.sqrt(r2 + 1e-4)

        # Organic breathing + audio-driven expansion/contraction.
        breath = 0.025 * math.sin(self._wave_clock * 1.15)
        if state_key == "SPEAKING":
            audio_expand = self._audio_smooth * 0.24 + self._audio_impulse * 0.14
        elif state_key == "HEARING":
            audio_expand = self._audio_smooth * 0.12
        elif state_key == "LISTENING":
            audio_expand = self._audio_smooth * 0.06
        elif state_key == "THINKING":
            audio_expand = -0.04 * (0.5 + 0.5 * math.sin(self._wave_clock * 2.4))
        else:
            audio_expand = 0.0

        desired_scale = self._radius_scale + breath + audio_expand

        # Occasional gentle flowing wave sweeping across the sand cloud.
        wave_envelope = 0.5 + 0.5 * math.sin(self._wave_clock * 0.42)
        wave_strength = (self._wave_amp * (0.45 + 0.55 * wave_envelope)) + (
            self._audio_smooth * (0.28 if state_key == "SPEAKING" else 0.10)
        )
        wave_field = np.sin(r * 6.0 - self._wave_clock * 3.8) * np.exp(-r2 * 0.65)

        # Slow 3D rotation of the home shape so the cloud feels sculptural & alive.
        rot_y = 0.16 * math.sin(t * 0.45) + t * self._swirl * 0.85
        cos_a = math.cos(rot_y)
        sin_a = math.sin(rot_y)
        tx = (self._base_x * cos_a - self._base_z * sin_a) * desired_scale
        tz = (self._base_x * sin_a + self._base_z * cos_a) * desired_scale
        ty = self._base_y * desired_scale

        # Subtle zero-gravity flow-field displacement (curl-like smooth waves).
        flow_amp = 0.28 + self._audio_smooth * (0.68 if state_key == "SPEAKING" else 0.30)
        fx = np.sin(y * 2.8 + t * 1.7 + z * 1.2) + 0.38 * np.cos(z * 3.6 - t * 1.2)
        fy = np.cos(x * 2.6 - t * 1.5 + z * 1.3) + 0.38 * np.sin(x * 3.4 + t * 1.0)
        fz = np.sin(x * 2.4 + y * 2.5 + t * 1.2)

        # Local grid-based attraction/repulsion between nearby sand grains.
        rep_x, rep_y = self._compute_local_repulsion()

        # Radial wave push driven gently by flow + real audio intensity.
        inv_r = 1.0 / r
        wx = (x * inv_r) * wave_field * wave_strength
        wy = (y * inv_r) * wave_field * wave_strength

        # Subtle organic swirl around Z axis (strongest in THINKING).
        swirl_force = self._swirl * (1.25 if state_key == "THINKING" else 0.7)
        sx = -y * swirl_force
        sy = x * swirl_force

        # Micro-shimmer jitter scaled with real amplitude (tiny, grain-like, never chaotic).
        jit = self._jitter * (0.4 + 1.4 * self._audio_smooth)
        jx = np.sin(self._phase + self._wave_clock * 9.5) * jit
        jy = np.cos(self._phase * 1.3 + self._wave_clock * 8.1) * jit

        ax = (tx - x) * self._spring_k + fx * flow_amp + rep_x * self._repulsion + wx + sx + jx
        ay = (ty - y) * self._spring_k + fy * flow_amp + rep_y * self._repulsion + wy + sy + jy
        az = (tz - z) * (self._spring_k * 0.9) + fz * (flow_amp * 0.65)

        # Damped symplectic Euler integration for silky motion without overshoot.
        damping = math.exp(-3.1 * dt)
        self._vx = (self._vx + ax * dt) * damping
        self._vy = (self._vy + ay * dt) * damping
        self._vz = (self._vz + az * dt) * damping

        self._x += self._vx * dt
        self._y += self._vy * dt
        self._z += self._vz * dt

        # Soft containment prevents stray grains from turning into random screen stars.
        r_after = np.sqrt(self._x * self._x + self._y * self._y + self._z * self._z + 1e-6)
        max_r = 1.32
        too_far = r_after > max_r
        if np.any(too_far):
            pull = max_r / r_after[too_far]
            self._x[too_far] *= pull
            self._y[too_far] *= pull
            self._z[too_far] *= pull

    def render_image(self) -> Image.Image:
        """Render the current sand cloud onto a pure #000000 RGB Pillow Image."""
        w, h = self.width, self.height
        scale = min(w, h) * 0.44
        cx = w * 0.5
        cy = h * 0.5

        # Gentle perspective projection for natural 3D depth.
        persp = 2.6 / np.clip(2.6 - self._z * 0.68, 1.35, 3.8)
        px = cx + self._x * scale * persp
        py = cy + self._y * scale * persp

        # Depth + subtle shimmer + real audio energy brightness modulation.
        depth_shade = np.clip(0.58 + (self._z + 1.0) * 0.32, 0.38, 1.22)
        shimmer = 0.88 + 0.12 * np.sin(self._phase + self._wave_clock * self._shimmer_rate)
        audio_boost = 1.0 + self._audio_smooth * 0.32
        lum = np.clip(self._base_lum * depth_shade * shimmer * self._brightness * audio_boost, 28.0, 255.0)

        # Bilinear subpixel splatting for ultra-smooth floating motion.
        ix0 = np.floor(px).astype(np.int32)
        iy0 = np.floor(py).astype(np.int32)
        fx = (px - ix0).astype(np.float32)
        fy = (py - iy0).astype(np.float32)

        valid = (ix0 >= 1) & (ix0 < w - 2) & (iy0 >= 1) & (iy0 < h - 2)
        ix0 = ix0[valid]
        iy0 = iy0[valid]
        fx = fx[valid]
        fy = fy[valid]
        lum = lum[valid]
        is_med = self._is_medium[valid]
        is_lg = self._is_large[valid]

        buf = np.zeros((h, w), dtype=np.float32)

        # Primary 2x2 subpixel weights (fine crisp sand grains).
        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy
        np.add.at(buf, (iy0, ix0), lum * w00)
        np.add.at(buf, (iy0, ix0 + 1), lum * w10)
        np.add.at(buf, (iy0 + 1, ix0), lum * w01)
        np.add.at(buf, (iy0 + 1, ix0 + 1), lum * w11)

        # Smooth compact 2x2 fuller round core for medium grains (no '+' artifacts).
        if np.any(is_med):
            mx, my, ml = ix0[is_med], iy0[is_med], lum[is_med] * 0.42
            np.add.at(buf, (my, mx), ml)
            np.add.at(buf, (my, mx + 1), ml * 0.85)
            np.add.at(buf, (my + 1, mx), ml * 0.85)
            np.add.at(buf, (my + 1, mx + 1), ml * 0.72)

        # Subtle occasional larger micro-grain (soft 3x3 Gaussian dot, never an orb).
        if np.any(is_lg):
            lx, ly, ll = ix0[is_lg], iy0[is_lg], lum[is_lg] * 0.38
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    d2 = dx * dx + dy * dy
                    weight = 1.0 if d2 == 0 else (0.52 if d2 == 1 else 0.24)
                    np.add.at(buf, (ly + dy, lx + dx), ll * weight)

        # Subtle cinema-grade white glow pass via smooth bilinearly upsampled blur (no boxy steps).
        bh = h // 4
        bw = w // 4
        if bh >= 8 and bw >= 8:
            crop = buf[: bh * 4, : bw * 4]
            small = crop.reshape(bh, 4, bw, 4).mean(axis=(1, 3))
            glow = small.copy()
            for _ in range(3):
                tmp = glow.copy()
                tmp[1:-1, :] = (glow[:-2, :] + glow[1:-1, :] * 2.0 + glow[2:, :]) * 0.25
                glow = tmp.copy()
                glow[:, 1:-1] = (tmp[:, :-2] + tmp[:, 1:-1] * 2.0 + tmp[:, 2:]) * 0.25
            glow_img = Image.fromarray(np.clip(glow, 0.0, 255.0).astype(np.uint8), mode="L")
            glow_up = np.asarray(
                glow_img.resize((bw * 4, bh * 4), resample=Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            glow_strength = 0.58 + self._audio_smooth * 0.22
            buf[: bh * 4, : bw * 4] += glow_up * glow_strength

        # Soft tone curve keeps dense core luminous white/silver while preserving individual grains.
        buf *= self._vignette
        toned = 255.0 * (1.0 - np.exp(-buf / 138.0))
        gray = np.clip(toned, 0.0, 255.0).astype(np.uint8)
        # Strictly pure black / white / silver / grey (identical R=G=B channels).
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        return Image.fromarray(rgb, mode="RGB")
