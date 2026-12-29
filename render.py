import argparse
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLE = "LIAM"
TAGLINE = "ENERGETIC"
SUBTITLE = "SOCIAL MEDIA CREATOR"
SAMPLE_RATE = 22050
BAND_COUNT = 32
WAVE_POINTS = 160


def decode_audio(path):
    command = [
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
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    raw = subprocess.check_output(command)
    return np.frombuffer(raw, dtype=np.float32).copy()


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    if not values.size:
        return values
    peak = float(np.percentile(values, 95))
    if peak <= 1e-6:
        return np.zeros_like(values)
    return np.clip(values / peak, 0, 1)


def smooth(values, width=5):
    if width <= 1:
        return values
    kernel = np.ones(width, dtype=np.float32) / width
    return np.convolve(values, kernel, mode="same")


def audio_features(samples, frame_count):
    rms = []
    waveforms = []
    bands = []
    edges = np.linspace(0, len(samples), frame_count + 1).astype(int)
    frequencies = np.fft.rfftfreq(2048, 1 / SAMPLE_RATE)
    band_edges = np.geomspace(30, 10000, BAND_COUNT + 1)
    band_indices = [
        np.where((frequencies >= band_edges[index]) & (frequencies < band_edges[index + 1]))[0]
        for index in range(BAND_COUNT)
    ]
    for index in range(frame_count):
        start = edges[index]
        end = max(edges[index + 1], start + 1)
        segment = samples[start:end]
        if len(segment) < 2:
            segment = np.pad(segment, (0, 2 - len(segment)))
        rms.append(float(np.sqrt(np.mean(segment * segment))))
        positions = np.linspace(0, len(segment) - 1, WAVE_POINTS)
        waveforms.append(np.interp(positions, np.arange(len(segment)), segment))
        windowed = segment * np.hanning(len(segment))
        spectrum = np.abs(np.fft.rfft(windowed, n=2048))
        band_values = []
        for indices in band_indices:
            if len(indices):
                band_values.append(float(np.mean(spectrum[indices])))
            else:
                band_values.append(0.0)
        bands.append(band_values)
    energy = normalize(smooth(rms, 7))
    waveforms = np.asarray(waveforms, dtype=np.float32)
    wave_scale = float(np.percentile(np.abs(waveforms), 95))
    if wave_scale > 1e-6:
        waveforms = np.clip(waveforms / wave_scale, -1, 1)
    bands = np.asarray(bands, dtype=np.float32)
    bands = np.column_stack(
        [normalize(smooth(bands[:, index], 5)) for index in range(BAND_COUNT)]
    )
    return energy, waveforms, bands


def make_background(width, height):
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[..., 0] = 7 + 12 * y + 8 * (1 - x)
    base[..., 1] = 8 + 5 * y
    base[..., 2] = 24 + 30 * y + 20 * (1 - y)
    distance = np.sqrt((x - 0.5) ** 2 + ((y - 0.45) * 1.4) ** 2)
    glow = np.exp(-distance * 4.5)
    base += glow[..., None] * np.array([35, 12, 65], dtype=np.float32)
    noise = np.random.default_rng(7).normal(0, 1.5, (height, width, 1)).astype(np.float32)
    base += noise
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


@lru_cache(maxsize=None)
def get_font(size):
    return ImageFont.load_default(size=size)


def centered_text(draw, position, text, font, fill, stroke=0, stroke_fill=(0, 0, 0, 255)):
    draw.text(
        position,
        text,
        font=font,
        fill=fill,
        anchor="mm",
        stroke_width=stroke,
        stroke_fill=stroke_fill,
    )


def band_color(position):
    cyan = np.array([70, 220, 255], dtype=np.float32)
    purple = np.array([155, 105, 255], dtype=np.float32)
    pink = np.array([255, 90, 180], dtype=np.float32)
    if position < 0.5:
        color = cyan * (1 - position * 2) + purple * (position * 2)
    else:
        color = purple * (1 - (position - 0.5) * 2) + pink * ((position - 0.5) * 2)
    return tuple(int(value) for value in color)


def render_frame(index, t, duration, energy, waveform, bands, background, width, height):
    frame = background.copy()
    tint_alpha = int(8 + 22 * energy[index])
    frame = Image.alpha_composite(
        frame, Image.new("RGBA", (width, height), (80, 20, 140, tint_alpha))
    )
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    shift = (t * 24) % 90
    for x in range(-height, width + height, 90):
        draw.line(
            [(x + shift, 0), (x + shift - height, height)],
            fill=(120, 100, 255, 18),
            width=2,
        )
    for particle in range(46):
        px = (particle * 137.3 + 23 * math.sin(t * 0.35 + particle)) % width
        py = height - ((t * (18 + particle % 7 * 4) + particle * 97) % (height + 160))
        radius = 1 + particle % 4
        alpha = int(40 + 100 * energy[index])
        draw.ellipse(
            (px - radius, py - radius, px + radius, py + radius),
            fill=(160, 220, 255, alpha),
        )
    center_x = width / 2
    center_y = height * 0.49
    base_radius = min(width, height) * 0.20
    for ring in range(4):
        radius = base_radius + ring * 34 + energy[index] * 22
        alpha = int((50 + 100 * energy[index]) / (1 + ring * 0.35))
        start = (t * 35 + ring * 80) % 360
        bounds = (center_x - radius, center_y - radius, center_x + radius, center_y + radius)
        draw.arc(bounds, start=start, end=start + 110, fill=(140, 120, 255, alpha), width=3)
        draw.arc(
            bounds,
            start=start + 180,
            end=start + 250,
            fill=(80, 220, 255, alpha),
            width=2,
        )
    points = []
    for point, value in enumerate(waveform[index]):
        x = 50 + (width - 100) * point / (len(waveform[index]) - 1)
        y = center_y + value * (70 + 100 * energy[index])
        points.append((x, y))
    draw.line(points, fill=(120, 110, 255, 50), width=14, joint="curve")
    draw.line(points, fill=(90, 220, 255, 120), width=7, joint="curve")
    draw.line(points, fill=(240, 250, 255, 240), width=2, joint="curve")
    margin = 46
    gap = 6
    bar_width = (width - 2 * margin - gap * (BAND_COUNT - 1)) / BAND_COUNT
    baseline = height * 0.79
    max_height = height * 0.20
    for band, value in enumerate(bands[index]):
        x = margin + band * (bar_width + gap)
        bar_height = 8 + value * max_height * (0.75 + 0.25 * energy[index])
        color = band_color(band / (BAND_COUNT - 1))
        draw.rounded_rectangle(
            (x, baseline - bar_height, x + bar_width, baseline),
            radius=max(2, int(bar_width / 2)),
            fill=(*color, 180),
        )
        draw.rounded_rectangle(
            (x, baseline + 8, x + bar_width, baseline + 8 + bar_height * 0.25),
            radius=max(2, int(bar_width / 2)),
            fill=(*color, 35),
        )
    centered_text(
        draw,
        (width / 2, 64),
        "AUDIO REACTIVE MOTION GRAPHICS",
        get_font(20),
        (170, 185, 230, 255),
    )
    visibility = min(1, t / 2, max(0, (duration - t) / 2))
    title_size = int(96 + 10 * energy[index])
    title_y = 150 + 8 * math.sin(t * 0.8)
    centered_text(
        draw,
        (width / 2, title_y),
        TITLE,
        get_font(title_size),
        (245, 248, 255, int(255 * visibility)),
        stroke=2,
        stroke_fill=(120, 70, 220, int(200 * visibility)),
    )
    centered_text(
        draw,
        (width / 2, 245),
        TAGLINE,
        get_font(34),
        (80, 225, 255, int(255 * visibility)),
    )
    centered_text(
        draw,
        (width / 2, 292),
        SUBTITLE,
        get_font(22),
        (200, 205, 235, int(255 * visibility)),
    )
    centered_text(
        draw,
        (width / 2, height - 88),
        "CREATE  /  CONNECT  /  GROW",
        get_font(18),
        (170, 180, 220, 180),
    )
    progress_start = 50
    progress_end = width - 50
    progress_y = height - 54
    draw.rounded_rectangle(
        (progress_start, progress_y, progress_end, progress_y + 6),
        radius=3,
        fill=(255, 255, 255, 35),
    )
    progress = progress_start + (progress_end - progress_start) * min(1, t / duration)
    draw.rounded_rectangle(
        (progress_start, progress_y, progress, progress_y + 6),
        radius=3,
        fill=(100, 220, 255, 180),
    )
    return Image.alpha_composite(frame, overlay).convert("RGB")


def encode_video(audio_path, output_path, width, height, fps, samples, features, background):
    energy, waveforms, bands = features
    duration = len(samples) / SAMPLE_RATE
    frame_count = max(1, math.ceil(duration * fps))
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
        f"{width}x{height}",
        "-r",
        str(fps),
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
        frame = render_frame(
            index,
            index / fps,
            duration,
            energy,
            waveforms,
            bands,
            background,
            width,
            height,
        )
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
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--stills", type=Path)
    parser.add_argument("--stills-only", action="store_true")
    args = parser.parse_args()
    samples = decode_audio(args.audio)
    duration = len(samples) / SAMPLE_RATE
    frame_count = max(1, math.ceil(duration * args.fps))
    features = audio_features(samples, frame_count)
    energy, waveforms, bands = features
    background = make_background(args.width, args.height)
    if args.stills_only:
        args.stills.mkdir(parents=True, exist_ok=True)
        for number, fraction in enumerate((0.08, 0.3, 0.55, 0.8, 0.95), start=1):
            index = min(frame_count - 1, int(fraction * frame_count))
            frame = render_frame(
                index,
                index / args.fps,
                duration,
                energy,
                waveforms,
                bands,
                background,
                args.width,
                args.height,
            )
            frame.save(args.stills / f"preview-{number}.png")
        return
    encode_video(
        args.audio,
        args.output,
        args.width,
        args.height,
        args.fps,
        samples,
        features,
        background,
    )


if __name__ == "__main__":
    main()
