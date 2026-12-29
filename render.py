import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 720
HEIGHT = 1280
FPS = 24
NAVY = (16, 42, 67)
BLUE = (37, 99, 235)
PANEL = (30, 64, 175)
PANEL_LIGHT = (96, 165, 250)
YELLOW = (250, 204, 21)
ORANGE = (249, 115, 22)
GREEN = (22, 163, 74)
RED = (220, 38, 38)
GRAY = (100, 116, 139)
LIGHT = (241, 245, 249)
WHITE = (255, 255, 255)
CYAN = (8, 145, 178)


def clamp(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def ease(value):
    value = clamp(value)
    return 1 - (1 - value) ** 3


def rotate(x, y, cx, cy, angle):
    radians = math.radians(angle)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    return cx + x * cosine - y * sine, cy + x * sine + y * cosine


@lru_cache(maxsize=None)
def get_font(size):
    return ImageFont.load_default(size=max(10, int(size)))


class Canvas:
    def __init__(self, draw, box):
        self.draw = draw
        self.x0, self.y0, self.x1, self.y1 = box
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0

    def point(self, x, y):
        return self.x0 + x * self.w, self.y0 + y * self.h

    def rect(self, x, y, w, h, fill, outline=None, width=1, radius=0):
        bounds = (*self.point(x, y), *self.point(x + w, y + h))
        if radius:
            self.draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=width)
        else:
            self.draw.rectangle(bounds, fill=fill, outline=outline, width=width)

    def ellipse(self, x, y, w, h, fill, outline=None, width=1):
        self.draw.ellipse(
            (*self.point(x, y), *self.point(x + w, y + h)),
            fill=fill,
            outline=outline,
            width=width,
        )

    def line(self, points, fill, width=1):
        self.draw.line([self.point(x, y) for x, y in points], fill=fill, width=width, joint="curve")

    def polygon(self, points, fill, outline=None):
        self.draw.polygon([self.point(x, y) for x, y in points], fill=fill)
        if outline:
            self.line(points + [points[0]], outline, width=3)

    def txt(self, x, y, text, fraction, fill, anchor="mm", stroke=0, stroke_fill=None):
        self.draw.text(
            self.point(x, y),
            text,
            font=get_font(fraction * self.w),
            fill=fill,
            anchor=anchor,
            stroke_width=stroke,
            stroke_fill=stroke_fill,
        )


def circle(c, cx, cy, radius, fill, outline=None, width=1):
    c.ellipse(cx - radius, cy - radius, radius * 2, radius * 2, fill, outline, width)


def pill(c, cx, cy, text, fill=BLUE, color=WHITE, fraction=0.035):
    font = get_font(fraction * c.w)
    text_width = c.draw.textlength(text, font=font) / c.w
    width = text_width + 0.08
    height = fraction * 2.2
    c.rect(cx - width / 2, cy - height / 2, width, height, fill, radius=int(height * c.h / 2))
    c.txt(cx, cy, text, fraction, color)


def sun(c, cx, cy, radius, t):
    for index in range(8):
        angle = 2 * math.pi * index / 8 + t * 0.15
        c.line(
            [
                (cx + math.cos(angle) * radius * 1.25, cy + math.sin(angle) * radius * 1.25),
                (cx + math.cos(angle) * radius * 1.65, cy + math.sin(angle) * radius * 1.65),
            ],
            YELLOW,
            width=5,
        )
    circle(c, cx, cy, radius, YELLOW)


def panel(c, cx, cy, w, h, angle=0):
    local = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    corners = [rotate(x, y, cx, cy, angle) for x, y in local]
    c.polygon(corners, PANEL, NAVY)
    for fraction in (1 / 3, 2 / 3):
        start = rotate(-w / 2 + fraction * w, -h / 2, cx, cy, angle)
        end = rotate(-w / 2 + fraction * w, h / 2, cx, cy, angle)
        c.line([start, end], PANEL_LIGHT, width=2)
        start = rotate(-w / 2, -h / 2 + fraction * h, cx, cy, angle)
        end = rotate(w / 2, -h / 2 + fraction * h, cx, cy, angle)
        c.line([start, end], PANEL_LIGHT, width=2)


def house(c, cx, cy, s):
    c.rect(cx - s * 0.42, cy - s * 0.05, s * 0.84, s * 0.62, WHITE, NAVY, 3, radius=8)
    c.polygon(
        [(cx - s * 0.52, cy - s * 0.05), (cx, cy - s * 0.52), (cx + s * 0.52, cy - s * 0.05)],
        BLUE,
        NAVY,
    )
    c.rect(cx - s * 0.1, cy + s * 0.22, s * 0.2, s * 0.35, ORANGE, NAVY, 2, radius=4)
    c.rect(cx - s * 0.32, cy + s * 0.08, s * 0.16, s * 0.16, CYAN, NAVY, 2)
    c.rect(cx + s * 0.16, cy + s * 0.08, s * 0.16, s * 0.16, CYAN, NAVY, 2)


def inverter(c, cx, cy, w, h, label=True):
    c.rect(cx - w / 2 + 0.01, cy - h / 2 + 0.02, w, h, (203, 213, 225), radius=12)
    c.rect(cx - w / 2, cy - h / 2, w, h, WHITE, NAVY, 3, radius=12)
    c.rect(cx - w * 0.32, cy - h * 0.32, w * 0.64, h * 0.22, LIGHT, NAVY, 2, radius=6)
    c.txt(cx, cy - h * 0.21, "DC / AC", 0.035, NAVY)
    circle(c, cx - w * 0.25, cy + h * 0.22, 0.015, GREEN)
    c.txt(cx + w * 0.05, cy + h * 0.2, "MICRO", 0.035, GRAY)
    if label:
        c.txt(cx, cy + h * 0.65, "INVERTER", 0.04, NAVY)


def outlet(c, cx, cy, s):
    c.rect(cx - s / 2, cy - s / 2, s, s, WHITE, NAVY, 3, radius=12)
    circle(c, cx - s * 0.18, cy - s * 0.12, s * 0.06, NAVY)
    circle(c, cx + s * 0.18, cy - s * 0.12, s * 0.06, NAVY)
    c.line([(cx - s * 0.18, cy + s * 0.15), (cx - s * 0.18, cy + s * 0.28)], NAVY, width=5)
    c.line([(cx + s * 0.18, cy + s * 0.15), (cx + s * 0.18, cy + s * 0.28)], NAVY, width=5)


def plug(c, cx, cy, s):
    c.rect(cx - s * 0.4, cy - s * 0.25, s * 0.6, s * 0.5, BLUE, NAVY, 3, radius=8)
    c.line([(cx + s * 0.2, cy - s * 0.12), (cx + s * 0.55, cy - s * 0.12)], GRAY, width=6)
    c.line([(cx + s * 0.2, cy + s * 0.12), (cx + s * 0.55, cy + s * 0.12)], GRAY, width=6)
    c.line([(cx - s * 0.4, cy), (cx - s * 0.7, cy)], BLUE, width=6)


def check(c, cx, cy, radius):
    circle(c, cx, cy, radius, GREEN)
    c.line(
        [
            (cx - radius * 0.45, cy),
            (cx - radius * 0.1, cy + radius * 0.35),
            (cx + radius * 0.5, cy - radius * 0.35),
        ],
        WHITE,
        width=8,
    )


def prohibition(c, cx, cy, radius):
    c.ellipse(cx - radius, cy - radius, radius * 2, radius * 2, None, RED, 8)
    c.line(
        [
            (cx - radius * 0.7, cy - radius * 0.7),
            (cx + radius * 0.7, cy + radius * 0.7),
        ],
        RED,
        width=8,
    )


def warning(c, cx, cy, s):
    c.polygon(
        [(cx, cy - s * 0.6), (cx - s * 0.6, cy + s * 0.5), (cx + s * 0.6, cy + s * 0.5)],
        YELLOW,
        ORANGE,
    )
    c.txt(cx, cy + s * 0.12, "!", s * 0.55, NAVY)


def stopwatch(c, cx, cy, radius, label, t):
    circle(c, cx, cy, radius, WHITE, NAVY, 5)
    c.rect(cx - radius * 0.18, cy - radius * 1.25, radius * 0.36, radius * 0.25, NAVY, radius=4)
    angle = (t * 1.5) % (2 * math.pi)
    c.line(
        [(cx, cy), (cx + math.cos(angle) * radius * 0.65, cy + math.sin(angle) * radius * 0.65)],
        ORANGE,
        width=5,
    )
    c.txt(cx, cy + radius * 0.35, label, 0.055, NAVY)


def phone(c, cx, cy, w, h, progress, t):
    c.rect(cx - w / 2, cy - h / 2, w, h, NAVY, radius=18)
    c.rect(cx - w * 0.42, cy - h * 0.42, w * 0.84, h * 0.84, WHITE, radius=10)
    c.txt(cx, cy - h * 0.28, "SOLAR APP", 0.035, NAVY)
    for index in range(5):
        height = 0.04 + 0.18 * clamp(progress * 1.4 - index * 0.12)
        c.rect(
            cx - w * 0.3 + index * w * 0.14,
            cy + h * 0.2 - height,
            w * 0.08,
            height,
            GREEN if index > 2 else BLUE,
            radius=3,
        )
    c.txt(cx, cy + h * 0.32, f"{int(100 + progress * 300)} W", 0.05, GREEN)
    circle(c, cx + w * 0.32, cy - h * 0.32, 0.012, GREEN)


def grid_tower(c, cx, cy, s):
    c.line([(cx - s * 0.25, cy + s * 0.5), (cx, cy - s * 0.5), (cx + s * 0.25, cy + s * 0.5)], GRAY, width=5)
    for fraction in (0.25, 0.5, 0.75):
        y = cy - s * 0.5 + fraction * s
        half = s * 0.25 * fraction
        c.line([(cx - half, y), (cx + half, y)], GRAY, width=3)
    c.line([(cx - s * 0.6, cy - s * 0.25), (cx + s * 0.6, cy - s * 0.25)], GRAY, width=3)
    c.line([(cx - s * 0.5, cy - s * 0.05), (cx + s * 0.5, cy - s * 0.05)], GRAY, width=3)


def document(c, cx, cy, w, h, title):
    c.rect(cx - w / 2, cy - h / 2, w, h, WHITE, NAVY, 3, radius=8)
    c.txt(cx, cy - h * 0.3, title, 0.04, NAVY)
    for index in range(3):
        y = cy - h * 0.05 + index * h * 0.16
        c.line([(cx - w * 0.32, y), (cx + w * 0.25, y)], GRAY, width=3)
    check(c, cx + w * 0.25, cy + h * 0.28, 0.05)


def shield(c, cx, cy, s):
    points = [
        (cx, cy - s * 0.55),
        (cx + s * 0.45, cy - s * 0.35),
        (cx + s * 0.38, cy + s * 0.2),
        (cx, cy + s * 0.55),
        (cx - s * 0.38, cy + s * 0.2),
        (cx - s * 0.45, cy - s * 0.35),
    ]
    c.polygon(points, GREEN, NAVY)
    c.line(
        [
            (cx - s * 0.2, cy),
            (cx - s * 0.05, cy + s * 0.15),
            (cx + s * 0.22, cy - s * 0.15),
        ],
        WHITE,
        width=8,
    )


def location_pin(c, cx, cy, s):
    circle(c, cx, cy - s * 0.15, s * 0.35, BLUE, NAVY, 3)
    c.polygon(
        [(cx - s * 0.28, cy + s * 0.05), (cx + s * 0.28, cy + s * 0.05), (cx, cy + s * 0.55)],
        BLUE,
        NAVY,
    )
    circle(c, cx, cy - s * 0.15, s * 0.12, WHITE)


def arrow(c, start, end, color, width=5):
    c.line([start, end], color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 0.045
    first = (
        end[0] - head * math.cos(angle - math.pi / 6),
        end[1] - head * math.sin(angle - math.pi / 6),
    )
    second = (
        end[0] - head * math.cos(angle + math.pi / 6),
        end[1] - head * math.sin(angle + math.pi / 6),
    )
    c.polygon([end, first, second], color)


def energy_dots(c, start, end, t, count=5):
    for index in range(count):
        fraction = (t * 0.45 + index / count) % 1
        x = start[0] + (end[0] - start[0]) * fraction
        y = start[1] + (end[1] - start[1]) * fraction
        circle(c, x, y, 0.012, YELLOW)


def intro_home(c, t, p):
    sun(c, 0.78, 0.18, 0.08, t)
    house(c, 0.43, 0.58, 0.55)
    panel(c, 0.43, 0.34, 0.42, 0.15, -12)
    circle(c, 0.82, 0.48, 0.09, YELLOW)
    c.txt(0.82, 0.48, "?", 0.11, NAVY)


def plug_in_kit(c, t, p):
    panel(c, 0.22, 0.28, 0.32, 0.18, -10)
    inverter(c, 0.52, 0.42, 0.2, 0.24, False)
    outlet(c, 0.82, 0.45, 0.16)
    c.line([(0.36, 0.36), (0.42, 0.42)], BLUE, width=5)
    c.line([(0.62, 0.45), (0.74, 0.45)], BLUE, width=5)
    energy_dots(c, (0.36, 0.36), (0.42, 0.42), t, 3)
    energy_dots(c, (0.62, 0.45), (0.74, 0.45), t, 3)
    stopwatch(c, 0.27, 0.75, 0.12, "2:00", t)
    check(c, 0.78, 0.2, 0.06)
    pill(c, 0.52, 0.75, "PLUG-IN KIT", BLUE)


def how_it_works(c, t, p):
    positions = [(0.28, 0.3), (0.72, 0.3), (0.28, 0.7), (0.72, 0.7)]
    labels = ["CHECK SPOT", "MOUNT PANEL", "INVERTER", "PLUG IN"]
    for index, (x, y) in enumerate(positions):
        c.rect(x - 0.2, y - 0.18, 0.4, 0.36, LIGHT, NAVY, 2, radius=12)
        circle(c, x - 0.13, y - 0.1, 0.04, BLUE)
        c.txt(x - 0.13, y - 0.1, str(index + 1), 0.04, WHITE)
        if index == 0:
            location_pin(c, x, y + 0.02, 0.12)
        elif index == 1:
            panel(c, x, y + 0.02, 0.22, 0.1, 0)
        elif index == 2:
            inverter(c, x, y + 0.02, 0.16, 0.18, False)
        else:
            plug(c, x, y + 0.02, 0.14)
        c.txt(x, y + 0.13, labels[index], 0.028, NAVY)


def step_spot(c, t, p):
    sun(c, 0.75, 0.18, 0.07, t)
    location_pin(c, 0.45, 0.42, 0.35)
    house(c, 0.45, 0.72, 0.35)
    pill(c, 0.5, 0.9, "CHECK YOUR SPOT", BLUE)


def sunny_locations(c, t, p):
    sun(c, 0.5, 0.12, 0.07, t)
    for index, (x, label) in enumerate(((0.22, "BALCONY"), (0.5, "PATIO"), (0.78, "WALL"))):
        c.rect(x - 0.14, 0.25, 0.28, 0.55, LIGHT, NAVY, 2, radius=10)
        if index == 0:
            c.line([(x - 0.1, 0.55), (x + 0.1, 0.55)], GRAY, width=5)
            for dx in (-0.1, -0.03, 0.04, 0.1):
                c.line([(x + dx, 0.4), (x + dx, 0.65)], GRAY, width=3)
            panel(c, x, 0.42, 0.2, 0.09, -10)
        elif index == 1:
            c.rect(x - 0.11, 0.6, 0.22, 0.08, (203, 213, 225), NAVY, 2)
            c.line([(x, 0.6), (x, 0.4)], GRAY, width=4)
            panel(c, x, 0.38, 0.2, 0.09, 0)
        else:
            c.rect(x - 0.1, 0.3, 0.2, 0.4, (226, 232, 240), NAVY, 2)
            panel(c, x, 0.45, 0.18, 0.12, 90)
        c.txt(x, 0.88, label, 0.03, NAVY)


def south_compass(c, t, p):
    circle(c, 0.5, 0.48, 0.28, WHITE, NAVY, 4)
    c.txt(0.5, 0.25, "N", 0.04, NAVY)
    c.txt(0.73, 0.48, "E", 0.04, NAVY)
    c.txt(0.5, 0.71, "S", 0.04, NAVY)
    c.txt(0.27, 0.48, "W", 0.04, NAVY)
    arrow(c, (0.5, 0.48), (0.5, 0.68), ORANGE, width=6)
    panel(c, 0.5, 0.68, 0.32, 0.1, 0)
    sun(c, 0.5, 0.85, 0.06, t)
    pill(c, 0.5, 0.15, "FACE SOUTH", BLUE)


def unblocked_sun(c, t, p):
    sun(c, 0.35, 0.18, 0.08, t)
    panel(c, 0.45, 0.68, 0.5, 0.16, 0)
    for index in range(4):
        c.line([(0.3 + index * 0.08, 0.28), (0.35 + index * 0.08, 0.55)], YELLOW, width=4)
    cloud_x = 0.7 + 0.2 * p
    circle(c, cloud_x, 0.35, 0.06, (203, 213, 225))
    circle(c, cloud_x + 0.06, 0.35, 0.05, (203, 213, 225))
    c.rect(cloud_x - 0.05, 0.35, 0.15, 0.05, (203, 213, 225))
    if p > 0.45:
        check(c, 0.8, 0.18, 0.06)
    pill(c, 0.5, 0.88, "PEAK HOURS: CLEAR", GREEN)


def step_mount(c, t, p):
    panel(c, 0.5, 0.42, 0.55, 0.22, -8)
    c.rect(0.25, 0.58, 0.5, 0.06, GRAY, NAVY, 2, radius=4)
    pill(c, 0.5, 0.75, "MOUNT THE PANEL", BLUE)


def mounting_kit(c, t, p):
    c.line([(0.1, 0.35), (0.45, 0.35)], GRAY, width=8)
    panel(c, 0.28, 0.28, 0.3, 0.1, 0)
    c.rect(0.22, 0.35, 0.12, 0.12, BLUE, NAVY, 2, radius=4)
    c.txt(0.28, 0.58, "RAIL CLAMP", 0.035, NAVY)
    c.line([(0.58, 0.25), (0.58, 0.55), (0.82, 0.55)], GRAY, width=8)
    circle(c, 0.58, 0.25, 0.025, NAVY)
    circle(c, 0.82, 0.55, 0.025, NAVY)
    c.txt(0.7, 0.68, "BRACKET", 0.035, NAVY)


def attach_railing(c, t, p):
    c.line([(0.5, 0.15), (0.5, 0.85)], (226, 232, 240), width=3)
    for x in (0.15, 0.25, 0.35, 0.45):
        c.line([(x, 0.4), (x, 0.75)], GRAY, width=4)
    c.line([(0.12, 0.45), (0.48, 0.45)], GRAY, width=5)
    c.line([(0.12, 0.65), (0.48, 0.65)], GRAY, width=5)
    panel(c, 0.3, 0.35, 0.3, 0.12, -10)
    c.txt(0.3, 0.88, "RAILING", 0.035, NAVY)
    c.line([(0.65, 0.55), (0.6, 0.8)], GRAY, width=5)
    c.line([(0.85, 0.55), (0.9, 0.8)], GRAY, width=5)
    c.line([(0.62, 0.55), (0.88, 0.55)], GRAY, width=5)
    panel(c, 0.75, 0.4, 0.3, 0.12, 0)
    c.txt(0.75, 0.88, "FLOOR STAND", 0.035, NAVY)


def no_drilling(c, t, p):
    c.rect(0.3, 0.35, 0.35, 0.2, BLUE, NAVY, 3, radius=10)
    c.rect(0.38, 0.5, 0.12, 0.25, BLUE, NAVY, 3, radius=6)
    c.line([(0.65, 0.45), (0.85, 0.45)], GRAY, width=6)
    prohibition(c, 0.55, 0.48, 0.28)
    pill(c, 0.5, 0.85, "NO DRILLING", RED)


def tighten_clamps(c, t, p):
    panel(c, 0.45, 0.35, 0.5, 0.16, 0)
    c.rect(0.2, 0.45, 0.55, 0.06, GRAY, NAVY, 2)
    c.rect(0.35, 0.45, 0.12, 0.15, BLUE, NAVY, 2, radius=4)
    end_y = 0.45 + 0.05 * math.sin(t * 3)
    c.line([(0.55, 0.65), (0.75, end_y)], GRAY, width=10)
    circle(c, 0.55, 0.65, 0.04, GRAY, NAVY, 2)
    if p > 0.4:
        check(c, 0.8, 0.2, 0.06)
    pill(c, 0.5, 0.85, "SECURE", GREEN)


def step_inverter(c, t, p):
    inverter(c, 0.5, 0.45, 0.35, 0.4, True)
    pill(c, 0.5, 0.85, "MICRO-INVERTER", BLUE)


def connect_dc(c, t, p):
    panel(c, 0.22, 0.35, 0.32, 0.18, -10)
    inverter(c, 0.75, 0.5, 0.22, 0.28, False)
    start = (0.36, 0.42)
    end = (0.62, 0.5)
    c.line([start, (0.5, 0.65), end], BLUE, width=6)
    plug_x = 0.5 + 0.12 * ease(p)
    plug(c, plug_x, 0.58, 0.1)
    c.txt(0.5, 0.8, "DC CABLE", 0.04, NAVY)
    if p > 0.7:
        energy_dots(c, start, end, t, 4)


def dc_to_ac(c, t, p):
    sun(c, 0.15, 0.18, 0.06, t)
    panel(c, 0.2, 0.38, 0.25, 0.14, -10)
    inverter(c, 0.5, 0.48, 0.2, 0.26, False)
    house(c, 0.82, 0.55, 0.3)
    arrow(c, (0.32, 0.48), (0.39, 0.48), YELLOW, width=5)
    arrow(c, (0.61, 0.48), (0.68, 0.48), GREEN, width=5)
    energy_dots(c, (0.32, 0.48), (0.68, 0.48), t, 6)
    pill(c, 0.2, 0.75, "SOLAR DC", BLUE)
    pill(c, 0.8, 0.85, "AC TO HOME", GREEN)


def step_plug(c, t, p):
    outlet(c, 0.62, 0.45, 0.25)
    plug(c, 0.35, 0.45, 0.18)
    arrow(c, (0.45, 0.45), (0.52, 0.45), BLUE, width=5)
    pill(c, 0.5, 0.82, "PLUG IT IN", BLUE)


def connect_ac(c, t, p):
    inverter(c, 0.22, 0.45, 0.22, 0.28, False)
    outlet(c, 0.78, 0.45, 0.2)
    c.line([(0.32, 0.5), (0.5, 0.65), (0.66, 0.5)], BLUE, width=6)
    plug_x = 0.52 + 0.12 * ease(p)
    plug(c, plug_x, 0.58, 0.1)
    c.txt(0.5, 0.82, "AC CABLE", 0.04, NAVY)
    if p > 0.7:
        energy_dots(c, (0.32, 0.5), (0.66, 0.5), t, 4)


def thats_it(c, t, p):
    check(c, 0.5, 0.42, 0.18)
    pill(c, 0.5, 0.75, "POWER ON", GREEN, WHITE, 0.05)


def home_circuit(c, t, p):
    inverter(c, 0.2, 0.45, 0.2, 0.26, False)
    house(c, 0.75, 0.52, 0.4)
    c.line([(0.3, 0.45), (0.55, 0.45)], GREEN, width=6)
    energy_dots(c, (0.3, 0.45), (0.55, 0.45), t, 5)
    c.line([(0.65, 0.5), (0.85, 0.5), (0.85, 0.65)], ORANGE, width=3)
    circle(c, 0.65, 0.5, 0.02, YELLOW)
    pill(c, 0.5, 0.85, "HOME CIRCUIT", GREEN)


def reduce_grid(c, t, p):
    grid_tower(c, 0.25, 0.45, 0.4)
    house(c, 0.75, 0.55, 0.35)
    arrow(c, (0.4, 0.45), (0.58, 0.45), GRAY, width=5)
    arrow(c, (0.5, 0.65), (0.5, 0.82), GREEN, width=6)
    pill(c, 0.5, 0.9, "LESS GRID POWER", GREEN)


def check_app(c, t, p):
    phone(c, 0.45, 0.48, 0.32, 0.5, p, t)
    circle(c, 0.8, 0.35, 0.06, GREEN)
    c.txt(0.8, 0.48, "LIGHT", 0.03, NAVY)
    sun(c, 0.15, 0.18, 0.06, t)
    pill(c, 0.5, 0.88, "CHECK GENERATION", BLUE)


def generation_seconds(c, t, p):
    sun(c, 0.2, 0.18, 0.07, t)
    phone(c, 0.42, 0.5, 0.3, 0.48, p, t)
    stopwatch(c, 0.8, 0.45, 0.12, "SEC", t)
    pill(c, 0.5, 0.88, "GENERATING", GREEN)


def done(c, t, p):
    check(c, 0.5, 0.42, 0.18)
    c.txt(0.5, 0.72, "DONE!", 0.09, GREEN)


def under_two_minutes(c, t, p):
    stopwatch(c, 0.5, 0.45, 0.22, "2:00", t)
    check(c, 0.75, 0.25, 0.07)
    pill(c, 0.5, 0.82, "UNDER 2 MIN", GREEN, WHITE, 0.045)


def warning_scene(c, t, p):
    warning(c, 0.5, 0.45, 0.45)
    pill(c, 0.5, 0.82, "WARNING", ORANGE, WHITE, 0.05)


def local_rules(c, t, p):
    document(c, 0.5, 0.45, 0.45, 0.55, "LOCAL RULES")
    warning(c, 0.78, 0.22, 0.16)
    pill(c, 0.5, 0.85, "CHECK BEFORE BUYING", BLUE)


def limits_registration(c, t, p):
    circle(c, 0.28, 0.42, 0.16, YELLOW, NAVY, 3)
    c.txt(0.28, 0.42, "800 W", 0.055, NAVY)
    c.txt(0.28, 0.65, "POWER LIMIT", 0.03, NAVY)
    document(c, 0.72, 0.45, 0.3, 0.45, "REGISTER")
    pill(c, 0.5, 0.85, "LIMIT + REGISTRATION", BLUE)


def certified_inverter(c, t, p):
    inverter(c, 0.28, 0.42, 0.2, 0.26, False)
    check(c, 0.4, 0.25, 0.05)
    c.txt(0.28, 0.72, "CERTIFIED", 0.032, GREEN)
    inverter(c, 0.72, 0.42, 0.2, 0.26, False)
    prohibition(c, 0.72, 0.42, 0.18)
    c.txt(0.72, 0.72, "NOT CERTIFIED", 0.032, RED)


def stay_safe(c, t, p):
    shield(c, 0.5, 0.38, 0.4)
    panel(c, 0.5, 0.72, 0.45, 0.14, 0)
    sun(c, 0.8, 0.18, 0.06, t)
    pill(c, 0.5, 0.9, "STAY SAFE", GREEN)


ILLUSTRATIONS = {
    "intro_home": intro_home,
    "plug_in_kit": plug_in_kit,
    "how_it_works": how_it_works,
    "step_spot": step_spot,
    "sunny_locations": sunny_locations,
    "south_compass": south_compass,
    "unblocked_sun": unblocked_sun,
    "step_mount": step_mount,
    "mounting_kit": mounting_kit,
    "attach_railing": attach_railing,
    "no_drilling": no_drilling,
    "tighten_clamps": tighten_clamps,
    "step_inverter": step_inverter,
    "connect_dc": connect_dc,
    "dc_to_ac": dc_to_ac,
    "step_plug": step_plug,
    "connect_ac": connect_ac,
    "thats_it": thats_it,
    "home_circuit": home_circuit,
    "reduce_grid": reduce_grid,
    "check_app": check_app,
    "generation_seconds": generation_seconds,
    "done": done,
    "under_two_minutes": under_two_minutes,
    "warning": warning_scene,
    "local_rules": local_rules,
    "limits_registration": limits_registration,
    "certified_inverter": certified_inverter,
    "stay_safe": stay_safe,
}


def make_chrome():
    y = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None]
    top = np.array([248, 250, 252], dtype=np.float32)
    bottom = np.array([232, 240, 254], dtype=np.float32)
    base = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for channel in range(3):
        base[..., channel] = top[channel] * (1 - y) + bottom[channel] * y
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((46, 226, 686, 866), radius=28, fill=(203, 213, 225, 255))
    draw.rounded_rectangle((40, 220, 680, 860), radius=28, fill=(*WHITE, 255))
    draw.text((WIDTH / 2, 42), "PLUG-IN SOLAR EXPLAINER", font=get_font(18), fill=BLUE, anchor="mm")
    draw.rounded_rectangle((50, 890, 670, 1090), radius=24, fill=(*NAVY, 255))
    draw.rounded_rectangle((50, 890, 58, 1090), radius=4, fill=(*YELLOW, 255))
    draw.rounded_rectangle((50, 1210, 670, 1218), radius=4, fill=(203, 213, 225, 255))
    return image


def wrap_lines(draw, text, font, max_width):
    lines = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_title(frame, title):
    draw = ImageDraw.Draw(frame)
    size = 38
    while True:
        font = get_font(size)
        lines = wrap_lines(draw, title, font, 620)
        if len(lines) <= 2 or size <= 28:
            break
        size -= 2
    line_height = size + 8
    total = len(lines) * line_height
    y = 72 + (120 - total) / 2
    for line in lines:
        draw.text((WIDTH / 2, y + line_height / 2), line, font=font, fill=NAVY, anchor="mm")
        y += line_height


def layout_words(draw, words, font, max_width):
    lines = []
    current = []
    current_width = 0
    for word in words:
        token = word["text"].strip()
        prefix = " " if word["text"].startswith(" ") and current else ""
        piece = prefix + token
        piece_width = draw.textlength(piece, font=font)
        if current and current_width + piece_width > max_width:
            lines.append(current)
            current = []
            current_width = 0
            piece = token
            piece_width = draw.textlength(piece, font=font)
        current.append((word, piece, piece_width))
        current_width += piece_width
    if current:
        lines.append(current)
    return lines


def draw_caption(frame, scene, t):
    draw = ImageDraw.Draw(frame)
    for size in (28, 26, 24, 22):
        font = get_font(size)
        lines = layout_words(draw, scene["words"], font, 572)
        line_height = int(size * 1.35)
        if len(lines) * line_height <= 150 or size == 22:
            break
    total = len(lines) * line_height
    y = 910 + (160 - total) / 2
    current_word = None
    if scene["start"] <= t <= scene["end"]:
        for word in scene["words"]:
            if word["start"] <= t:
                current_word = word
            else:
                break
    for line in lines:
        x = 74
        for word, piece, width in line:
            if word is current_word:
                draw.rounded_rectangle(
                    (x - 3, y - 2, x + width + 3, y + line_height - 3),
                    radius=6,
                    fill=YELLOW,
                )
                color = NAVY
            else:
                color = WHITE
            draw.text((x, y), piece, font=font, fill=color)
            x += width
        y += line_height


def render_scene(scene, index, script, chrome, t):
    frame = chrome.copy()
    draw_title(frame, scene["title"])
    local = max(0, t - scene["start"])
    duration = max(0.01, scene["end"] - scene["start"])
    progress = clamp(local / duration)
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    canvas = Canvas(ImageDraw.Draw(layer), (60, 240, 660, 840))
    ILLUSTRATIONS[scene["illustration"]](canvas, local, progress)
    frame = Image.alpha_composite(frame, layer)
    draw_caption(frame, scene, t)
    draw = ImageDraw.Draw(frame)
    draw.text(
        (WIDTH / 2, 1150),
        f"SCENE {index + 1:02d} / {len(script['scenes']):02d}",
        font=get_font(16),
        fill=GRAY,
        anchor="mm",
    )
    progress_width = 620 * clamp(t / script["duration"])
    draw.rounded_rectangle((50, 1210, 50 + progress_width, 1218), radius=4, fill=BLUE)
    return frame.convert("RGB")


def render_frame(script, chrome, t):
    scenes = script["scenes"]
    index = 0
    for scene_index, scene in enumerate(scenes):
        if t >= scene["start"]:
            index = scene_index
        else:
            break
    return render_scene(scenes[index], index, script, chrome, t)


def audio_duration(path):
    raw = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ]
    )
    return len(raw) / 4 / 16000


def encode_video(audio_path, output_path, script, chrome, duration):
    frame_count = max(1, math.ceil(duration * FPS))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for index in range(frame_count):
        frame = render_frame(script, chrome, index / FPS)
        process.stdin.write(frame.tobytes())
        if index % 120 == 0:
            print(f"Rendered {index}/{frame_count} frames", flush=True)
    process.stdin.close()
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"ffmpeg exited with code {return_code}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--script", type=Path, default=Path(__file__).with_name("script.json"))
    parser.add_argument("--stills", type=Path)
    parser.add_argument("--stills-only", action="store_true")
    args = parser.parse_args()
    with open(args.script) as handle:
        script = json.load(handle)
    chrome = make_chrome()
    if args.stills_only:
        args.stills.mkdir(parents=True, exist_ok=True)
        for index, scene in enumerate(script["scenes"]):
            midpoint = (scene["start"] + scene["end"]) / 2
            frame = render_scene(scene, index, script, chrome, midpoint)
            frame.save(args.stills / f"scene-{index:02d}.png")
        return
    duration = audio_duration(args.audio)
    encode_video(args.audio, args.output, script, chrome, duration)


if __name__ == "__main__":
    main()
