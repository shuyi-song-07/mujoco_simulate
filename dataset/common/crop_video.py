"""Persistent viewing videos encoded from the exact retained training RGB rows."""
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def verify_video(path, count, fps, width, height):
    seen = 0
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if (frame.pts is None or (frame.width, frame.height) != (width, height)
                    or abs(float(frame.pts * frame.time_base) - seen / fps) > .001):
                raise ValueError('Processed video dimensions/timestamps differ from retained rows')
            seen += 1
    if seen != count:
        raise ValueError(f'Processed video frame count mismatch: {seen}/{count}')
    return {'frames': seen, 'fps': fps, 'width': width, 'height': height, 'decoded': True}


def render_rgb(rgb_path, output, fps):
    frames = np.load(rgb_path, mmap_mode='r', allow_pickle=False)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
        raise ValueError('Expected nonempty retained uint8 RGB images')
    rate = Fraction(str(fps)).limit_denominator(100000)
    if rate <= 0:
        raise ValueError('Invalid processed video rate')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.partial.mp4')
    try:
        with av.open(str(temporary), 'w') as container:
            stream = container.add_stream('libx264', rate=rate)
            stream.width, stream.height = frames.shape[2], frames.shape[1]
            stream.pix_fmt = 'yuv420p'
            stream.options = {'crf': '18', 'preset': 'veryfast', 'movflags': '+faststart'}
            for i, pixels in enumerate(frames):
                frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                frame.pts, frame.time_base = i, 1 / rate
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        result = verify_video(temporary, len(frames), float(rate), frames.shape[2], frames.shape[1])
        temporary.replace(output)
        return result
    finally:
        frames._mmap.close()
        temporary.unlink(missing_ok=True)
