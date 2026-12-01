"""Play actual source frames; never synthesize rotations from a still image."""
from pathlib import Path
from statistics import median
import tkinter as tk
from PIL import Image, ImageTk
import os
import tempfile
from .paths import data_root

ASSETS = Path(__file__).parent / 'assets'
SIZE = (128, 128)
MAX_FRAMES = 600


def source_count(path):
    with Image.open(path) as im:
        count = getattr(im, 'n_frames', 1)
        if count < 2:
            raise ValueError(f'This file is {im.format} with only one frame. Choose the original animated GIF/APNG from disk.')
        if count > MAX_FRAMES:
            raise ValueError(f'Choose a shorter animation (maximum {MAX_FRAMES} frames).')
        if im.width * im.height > 4_000_000:
            raise ValueError('Animation must be at most 4 megapixels per frame.')
        return count


def fit(im):
    image = im.convert('RGBA')
    image.thumbnail(SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', SIZE, (0, 255, 0, 255))
    canvas.alpha_composite(image, ((SIZE[0]-image.width)//2, (SIZE[1]-image.height)//2))
    return canvas.convert('RGB')


def decode_loop(path, start=0, end=None):
    count = source_count(path)
    end = count-1 if end is None else end
    if not 0 <= start < end < count:
        raise ValueError(f'Choose inclusive frame numbers between 0 and {count-1}, start < end.')
    frames, delays = [], []
    previous = None
    with Image.open(path) as im:
        for i in range(start, end+1):
            im.seek(i)
            frame = fit(im)
            signature = frame.tobytes()
            if signature == previous:
                continue  # do not preserve an idle hold as repeated frames
            previous = signature
            frames.append(frame)
            delays.append(max(20, int(im.info.get('duration', 50) or 50)))
    while len(frames)>1 and frames[-1].tobytes()==frames[0].tobytes():
        frames.pop(); delays.pop()
    if len(frames)<2:
        raise ValueError('Selected range has no moving frames.')
    # A long frame delay is an idle hold, not a rotation frame. Preserve normal
    # source delays, but cap outliers; manual range selects a single real turn.
    normal = [d for d in delays if d <= 150]
    cap = max(50, min(150, round(median(normal)*1.5))) if normal else 50
    return frames, [min(d, cap) for d in delays]


class ProcessingCat(tk.Label):
    def __init__(self, parent, *, x_pad=18, y_pad=18):
        super().__init__(parent, bd=0, highlightthickness=0, relief='flat', takefocus=0)
        self.index = 0
        self.timer = None
        self.frames = []
        self.delays = []
        self.load_error = None
        self.loop_path = data_root() / 'custom-cat-loop.png'
        legacy = ASSETS / 'custom-cat-loop.png'
        with Image.open(ASSETS / 'cat-idle.png') as image:
            self.idle = ImageTk.PhotoImage(fit(image), master=self)
        try:
            self.set_frames(*decode_loop(self.loop_path if self.loop_path.is_file()
                                         else legacy if legacy.is_file() else ASSETS / 'bundled-cat-loop.png'))
        except Exception as exc:
            self.load_error = str(exc)
            self.configure(image=self.idle)
        self.place(relx=1.0, x=-x_pad, y=y_pad, anchor='ne')

    def set_frames(self, frames, delays):
        photos = [ImageTk.PhotoImage(frame, master=self) for frame in frames]
        self.stop()
        self.frames = photos
        self.delays = delays
        self.index = 0
        self.configure(image=self.idle)

    def import_loop(self, path, start=0, end=None):
        frames, delays = decode_loop(path, start, end)
        # Save only real decoded frames, losslessly, not the simulated spin.
        self.loop_path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(suffix='.png', dir=self.loop_path.parent)
        os.close(fd)
        try:
            frames[0].save(name, format='PNG', save_all=True, append_images=frames[1:],
                           duration=delays, loop=0, disposal=0, blend=0)
            self.set_frames(frames, delays)
            os.replace(name, self.loop_path)
        finally:
            Path(name).unlink(missing_ok=True)
        return len(frames)

    def start(self):
        if self.timer is None and len(self.frames)>1:
            self.configure(image=self.frames[self.index])
            self.timer = self.after(self.delays[self.index], self._tick)

    def _tick(self):
        self.index = (self.index+1) % len(self.frames)
        self.configure(image=self.frames[self.index])
        self.timer = self.after(self.delays[self.index], self._tick)

    def stop(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        self.index = 0
        self.configure(image=self.idle)

    def destroy(self):
        self.stop()
        super().destroy()
