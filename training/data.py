"""Paired, time-coherent degradations. All images use full-range RGB."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def load_split(manifest: Path, crop: int, limit: int):
    paths = json.loads(manifest.read_text())
    clips, seen, ids = {}, set(), {}
    for split in ('train', 'validation'):
        if not isinstance(paths.get(split), list) or not paths[split]:
            raise ValueError(f'Provide a nonempty {split} list')
        clips[split], ids[split] = [], []
        for name in paths[split]:
            path = (manifest.parent / name).resolve()
            fingerprint = digest(path)
            if fingerprint in seen:
                raise ValueError(f'Duplicate source across clips or splits: {path}')
            seen.add(fingerprint)
            if path.suffix == '.npy':
                video = np.load(path, mmap_mode='r', allow_pickle=False)[:limit]
            else:
                info = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                                '-show_entries', 'stream=width,height', '-of', 'json', path])
                stream = json.loads(info)['streams'][0]
                pixels = subprocess.check_output(['ffmpeg', '-v', 'error', '-noautorotate', '-i', path,
                    '-map', '0:v:0', '-an', '-frames:v', str(limit), '-pix_fmt', 'rgb24', '-fps_mode',
                    'passthrough', '-f', 'rawvideo', '-'])
                video = np.frombuffer(pixels, np.uint8).reshape(-1, stream['height'], stream['width'], 3)
            if (video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8 or
                    len(video) < 5 or min(video.shape[1:3]) < 4 * crop):
                raise ValueError(f'Expected >=5 RGB8 frames, at least {4*crop} square: {path} {video.shape}')
            clips[split].append(video)
            ids[split].append(fingerprint)
    return clips, ids


def transcode(frames, codec, quality):
    h, w = frames.shape[1:3]
    settings = {'h264': ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(quality), '-f', 'h264'],
                'mpeg4': ['-c:v', 'mpeg4', '-q:v', str(quality), '-f', 'm4v'],
                'mjpeg': ['-c:v', 'mjpeg', '-q:v', str(quality), '-f', 'mjpeg']}[codec]
    command = ['ffmpeg', '-v', 'error', '-threads', '1']
    stream = subprocess.check_output(command + ['-f', 'rawvideo', '-s', f'{w}x{h}', '-pix_fmt', 'rgb24',
        '-i', '-', '-pix_fmt', 'yuvj420p' if codec == 'mjpeg' else 'yuv420p', '-threads', '1',
        *settings, '-'], input=frames.tobytes())
    result = subprocess.check_output(command + ['-f', settings[-1], '-i', '-', '-pix_fmt', 'rgb24',
        '-f', 'rawvideo', '-'], input=stream)
    return np.frombuffer(result, np.uint8).reshape(frames.shape)


PROFILES = ('clean', 'camera', 'web', 'motion', 'legacy', 'lowlight', 'copy')


def degrade(target, rng, profile):
    """Use one kernel/codec per sequence. Sensor noise varies per frame."""
    if profile not in PROFILES:
        raise ValueError(profile)
    n, h, w, _ = target.shape
    size = (w // 4, h // 4)
    low = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in target])
    if profile == 'clean':
        return low
    if profile == 'motion':
        kernel = np.zeros((3, 3), np.float32)
        kernel[1] = [.25, .5, .25]
        if rng.integers(2):
            kernel = kernel.T
        low = np.stack([cv2.filter2D(f, -1, kernel) for f in low])
    elif profile in ('lowlight', 'legacy'):
        sigma = rng.uniform(.3, .7)
        low = np.stack([cv2.GaussianBlur(f, (3, 3), sigma) for f in low])
    if profile == 'legacy':
        for f in low:
            ycc = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb)
            ycc[:, :, 1:] = cv2.GaussianBlur(ycc[:, :, 1:], (7, 3), 2)
            f[:] = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    if profile in ('lowlight', 'camera', 'legacy'):
        sd = rng.uniform(3, 10) if profile == 'lowlight' else rng.uniform(.5, 3)
        low = np.clip(low + rng.normal(0, sd, low.shape), 0, 255).astype(np.uint8)
    if profile == 'camera':
        return transcode(low, 'mjpeg', rng.integers(3, 12))
    if profile in ('legacy', 'copy'):
        low = transcode(low, 'mpeg4', rng.integers(3, 10))
        if profile == 'legacy':
            return low
    return transcode(low, 'h264', rng.integers(17, 34))


def sample(clip, crop, seed, profile):
    rng = np.random.default_rng(seed)
    t = int(rng.integers(len(clip) - 4))
    side = crop * 4
    y = int(rng.integers(clip.shape[1] - side + 1))
    x = int(rng.integers(clip.shape[2] - side + 1))
    target = clip[t:t+5, y:y+side, x:x+side]
    if rng.integers(2):
        target = target[:, :, ::-1]
    if rng.integers(2):
        target = target[::-1]
    target = np.ascontiguousarray(target)
    low = degrade(target, rng, profile)
    lanczos = np.stack([cv2.resize(f, (side, side), interpolation=cv2.INTER_LANCZOS4) for f in low])
    return low, target, lanczos
