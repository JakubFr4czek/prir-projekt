from pathlib import Path
import numpy as np

out = Path("frames")
out.mkdir(exist_ok=True)
y, x = np.ogrid[:1080, :1920]
for t in range(120):
    checker = ((x + 3*t)//57 + (y + 2*t)//41) % 2
    texture = ((x ^ y) + 7*t) % 29
    ramp = (x + 2*y + 5*t) % 83
    pixels = (17 + 85*checker + texture + ramp).astype("uint8")
    disk = (x - (160 + 12*t))**2 + (y - (240 + 4*t))**2 < 117**2
    pixels[disk] = 245
    (out / f"frame_{t:06d}.pgm").write_bytes(b"P5\n1920 1080\n255\n" + pixels.tobytes())
