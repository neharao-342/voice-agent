"""Synthetic webcam stream with ground-truth scene labels, for evaluating the frame filter.

Each frame is labelled with a scene_id. A "scene" is a distinct visual state a user could ask
about (an object held up, a label changed, the light switched off...). Frames during a
transition (hand moving an object in or out, motion blurred) are labelled -1.

Built-in nuisances that must NOT count as new information:
  * sensor noise on every frame
  * a person in frame who sways constantly
  * auto-exposure flicker and 1-2 px camera jitter
  * a hand waving through the frame and leaving (transient)
"""
from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 640, 480
COLORS = {"red": (200, 50, 45), "blue": (40, 80, 200), "green": (50, 160, 70), "yellow": (230, 200, 40),
          "white": (235, 235, 235), "black": (25, 25, 25), "orange": (240, 130, 30), "purple": (120, 60, 160)}
LABELS = ["MILK", "JUICE", "TEA", "SOAP", "RICE", "SALT", "OIL", "BOOK", "PENS", "KEYS", "MAP", "CAKE"]
SLOTS = [(110, 330), (250, 340), (400, 335), (530, 330)]           # where objects sit / are held


@dataclass
class Obj:
    kind: str           # box | cup | bottle | ball
    color: str
    slot: int
    label: str | None = None


@dataclass
class Scene:
    bg: tuple[int, int, int]
    light: float = 1.0
    objs: list[Obj] = field(default_factory=list)

    def describe(self) -> str:
        parts = [f"{o.color} {o.kind}" + (f" labelled {o.label}" if o.label else "") for o in self.objs]
        return (", ".join(parts) or "nothing held up") + ("" if self.light > 0.8 else " (lights off)")


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


FONT = _font(24)


def draw_obj(d: ImageDraw.ImageDraw, o: Obj, dx: float = 0, dy: float = 0) -> None:
    cx, cy = SLOTS[o.slot]
    cx += dx; cy += dy
    c = COLORS[o.color]
    if o.kind == "box":
        d.rectangle([cx - 55, cy - 45, cx + 55, cy + 45], fill=c, outline=(20, 20, 20), width=3)
    elif o.kind == "cup":
        d.rectangle([cx - 35, cy - 45, cx + 35, cy + 45], fill=c, outline=(20, 20, 20), width=3)
        d.arc([cx + 20, cy - 25, cx + 60, cy + 15], -90, 90, fill=c, width=8)
    elif o.kind == "bottle":
        d.rectangle([cx - 25, cy - 40, cx + 25, cy + 60], fill=c, outline=(20, 20, 20), width=3)
        d.rectangle([cx - 10, cy - 70, cx + 10, cy - 40], fill=c, outline=(20, 20, 20), width=3)
    else:
        d.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=c, outline=(20, 20, 20), width=3)
    if o.label:
        tc = (0, 0, 0) if sum(c) > 400 else (255, 255, 255)
        d.text((cx, cy), o.label, fill=tc, font=FONT, anchor="mm")


def render(scene: Scene, t: float, rng: np.random.Generator, moving: list[tuple[Obj, float, float]] = (),
           hand: float | None = None, blur: float = 0.0) -> Image.Image:
    im = Image.new("RGB", (W, H), scene.bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 400, W, H], fill=tuple(int(v * 0.7) for v in scene.bg))        # desk
    sway = 4 * math.sin(t * 1.7) + 2 * math.sin(t * 0.6)                           # person always moves a bit
    px = 320 + sway
    d.ellipse([px - 150, 260, px + 150, 520], fill=(70, 75, 95))                      # shoulders
    d.ellipse([px - 60, 120 + sway * 0.3, px + 60, 270 + sway * 0.3], fill=(205, 160, 130))   # head
    for o in scene.objs:
        if not any(m[0] is o for m in moving):
            draw_obj(d, o)
    for o, dx, dy in moving:
        draw_obj(d, o, dx, dy)
    if hand is not None:                                                            # transient hand wave
        hx = -100 + hand * (W + 200)
        d.ellipse([hx - 60, 180, hx + 60, 330], fill=(210, 165, 135))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, dtype=np.float32)
    a *= scene.light * (1 + rng.normal(0, 0.015))                                   # exposure flicker
    a += rng.normal(0, 3.0, a.shape)                                                # sensor noise
    jx, jy = rng.integers(-1, 2, 2)                                                 # camera jitter
    a = np.roll(a, (int(jy), int(jx)), axis=(0, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def to_jpeg(im: Image.Image, q: int = 70) -> bytes:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def random_change(scene: Scene, rnd: random.Random) -> tuple[str, Scene, list]:
    """Returns (kind, new_scene, transition_spec)."""
    free = [s for s in range(len(SLOTS)) if s not in {o.slot for o in scene.objs}]
    ops = ["add"] * 4 + ["relabel"] * 2 + ["swap"] * 2 + ["move", "remove", "light", "bg"]
    if not scene.objs:
        ops = ["add"]
    while True:
        op = rnd.choice(ops)
        if op == "add" and free:
            o = Obj(rnd.choice(["box", "cup", "bottle", "ball"]), rnd.choice(list(COLORS)), rnd.choice(free))
            if o.kind in ("box", "bottle") and rnd.random() < 0.7:
                o.label = rnd.choice(LABELS)
            return "add", replace(scene, objs=scene.objs + [o]), [("in", o)]
        if op == "remove" and scene.objs:
            o = rnd.choice(scene.objs)
            return "remove", replace(scene, objs=[x for x in scene.objs if x is not o]), [("out", o)]
        if op == "relabel":
            lab = [o for o in scene.objs if o.label]
            if lab:
                o = rnd.choice(lab)
                n = replace(o, label=rnd.choice([l for l in LABELS if l != o.label]))
                return "relabel", replace(scene, objs=[n if x is o else x for x in scene.objs]), []
        if op == "swap" and scene.objs:
            o = rnd.choice(scene.objs)
            n = replace(o, color=rnd.choice([c for c in COLORS if c != o.color]))
            return "swap", replace(scene, objs=[n if x is o else x for x in scene.objs]), [("out", o), ("in", n)]
        if op == "move" and scene.objs and free:
            o = rnd.choice(scene.objs)
            n = replace(o, slot=rnd.choice(free))
            return "move", replace(scene, objs=[n if x is o else x for x in scene.objs]), [("move", o, n)]
        if op == "light":
            return "light", replace(scene, light=0.45 if scene.light > 0.8 else 1.0), []
        if op == "bg":
            bg = tuple(rnd.randint(90, 200) for _ in range(3))
            return "bg", replace(scene, bg=bg), []


def generate(seconds: float = 120, fps: float = 5, seed: int = 0):
    """Yields (t, jpeg_bytes, scene_id, info) for every frame."""
    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)
    scene = Scene(bg=(150, 160, 170))
    scenes = [scene]
    sid = 0
    t, dt = 0.0, 1 / fps
    frames = []
    while t < seconds:
        # stable segment, maybe with a transient hand wave
        dur = rnd.uniform(3.0, 8.0)
        wave_at = rnd.uniform(0.8, dur - 1.0) if rnd.random() < 0.35 and dur > 2.5 else None
        seg_start = t
        while t < seg_start + dur and t < seconds:
            rel = t - seg_start
            hand = None
            if wave_at is not None and wave_at <= rel < wave_at + 0.5:
                hand = (rel - wave_at) / 0.5
            im = render(scene, t, rng, hand=hand, blur=1.5 if hand is not None else 0)
            frames.append((t, to_jpeg(im), sid, "wave" if hand is not None else "stable"))
            t += dt
        if t >= seconds:
            break
        kind, new_scene, trans = random_change(scene, rnd)
        # transition frames
        tdur = rnd.uniform(0.4, 1.0) if trans else 0.0
        t_tr = t
        while t < t_tr + tdur and t < seconds:
            k = (t - t_tr) / tdur
            moving = []
            base = scene
            for spec in trans:
                if spec[0] == "in":
                    moving.append((spec[1], 0, (1 - k) * 260))
                    base = replace(base, objs=[o for o in base.objs if o is not spec[1]])
                elif spec[0] == "out":
                    moving.append((spec[1], 0, k * 260))
                else:   # move from old slot to new slot
                    o_old, o_new = spec[1], spec[2]
                    (x0, y0), (x1, y1) = SLOTS[o_old.slot], SLOTS[o_new.slot]
                    moving.append((o_old, (x1 - x0) * k, (y1 - y0) * k - 60 * math.sin(math.pi * k)))
            im = render(base, t, rng, moving=moving, blur=2.0)
            frames.append((t, to_jpeg(im), -1, f"transition:{kind}"))
            t += dt
        scene = new_scene
        scenes.append(scene)
        sid += 1
    return frames, scenes
