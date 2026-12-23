"""Seeded analog clocks drawn from geometry, without external images."""
import math
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEED = 20261223
SIDE = 640
ROMAN = "XII I II III IV V VI VII VIII IX X XI".split()
FONTS = [f for f in ("arial.ttf", "times.ttf", "georgiab.ttf", "calibri.ttf",
                      "consolab.ttf", "arialbd.ttf", "cambria.ttc", "verdana.ttf")
         if (Path("C:/Windows/Fonts") / f).exists()] or ["DejaVuSans.ttf"]


def schedule(count, seed=SEED):
    """An expansion by 10k preserves all previous images and annotations."""
    if count <= 0:
        raise ValueError("positive count required")
    for offset in range(0, count, 10000):
        rng = random.Random(seed + offset)
        n = min(10000, count - offset)
        minutes = [(i + offset) % 60 for i in range(n)]
        seconds = [i < n // 2 for i in range(n)]
        scenes = [i < round(0.15*n) for i in range(n)]
        for flags in (minutes, seconds, scenes):
            rng.shuffle(flags)
        for i, (m, second, scene) in enumerate(zip(minutes, seconds, scenes)):
            h = rng.randint(1, 12)
            if (m >= 55 or m <= 5) and rng.random() < 0.24:
                h = 11 if m >= 55 else 12
            elif 18 <= m <= 42 and rng.random() < 0.16:
                h = 12
            yield offset+i, h, m, second, scene, seed


def angles(h, m):
    return (h % 12) * 30 + m * 0.5, m * 6


@lru_cache(maxsize=256)
def font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def background(rng, gen):
    color = np.array([rng.randint(60, 220) for _ in range(3)], np.float32)
    style = rng.randrange(4)
    if style == 0:
        return Image.new("RGB", (SIDE, SIDE), tuple(map(int, color)))
    if style == 1:
        luma = np.broadcast_to(np.linspace(-50, 50, SIDE, dtype=np.float32)[:, None], (SIDE, SIDE))
    elif style == 2:
        luma = gen.normal(0, 15, (SIDE, SIDE)).astype(np.float32)
    else:
        luma = cv2.resize(gen.normal(0, 7, (42, 42)).astype(np.float32), (SIDE, SIDE))
        for y in range(0, SIDE, 72):
            luma[y:y+3] -= 33
            for x in range((y//72 % 2)*72, SIDE, 144):
                luma[y:y+72, x:x+3] -= 28
    return Image.fromarray((luma[:, :, None] + color).clip(0, 255).astype("uint8"))


def render(job):
    index, h, m, second, scene, seed = job
    rng = random.Random((seed << 32) + index)
    gen = np.random.default_rng([seed, index])
    cv2.setNumThreads(1)
    image = background(rng, gen)
    draw = ImageDraw.Draw(image)
    radius = round(SIDE * (rng.uniform(.15, .40) if scene else rng.uniform(.65, .78))/2)
    x, y = SIDE//2, SIDE//2
    if scene:
        low = round(1.12*radius) + 62
        while math.hypot(x-320, y-320) < 82:
            x, y = rng.randint(low, SIDE-low), rng.randint(low, SIDE-low)
    else:
        x += rng.randint(-12, 12)
        y += rng.randint(-12, 12)

    def circle(r, fill, shift=0):
        draw.ellipse((x-r+shift, y-r+shift, x+r+shift, y+r+shift), fill=fill)

    def point(degrees, length, width=0):
        a = math.radians(degrees)
        return (round(x+radius*(length*math.sin(a)+width*math.cos(a))),
                round(y+radius*(-length*math.cos(a)+width*math.sin(a))))

    face = rng.choice(["#fffef8", "#ebddbd", "#20252b", "#c99560"])
    ink = "#f7ecd7" if face == "#20252b" else rng.choice(["#151917", "#17263c", "#3a2116"])
    frame = rng.choice(["#2e3034", "#895531", "#a59b80", "#72261e", "#e0e1df", "#242121"])
    circle(round(radius*1.10), "#424043", round(radius*.035))
    circle(round(radius*1.10), frame)
    circle(round(radius*1.025), "#918575")
    circle(radius, face)
    if face == "#c99560":
        for yy in range(-radius, radius, 3):
            length = int(math.sqrt(radius**2 - yy**2))
            draw.line((x-length, y+yy, x+length, y+yy), fill=rng.choice(["#ce9e68", "#be8d55"]))
    style = rng.randrange(4)
    name = rng.choice(FONTS)
    if style != 3:
        for j in range(60):
            major = j % 5 == 0
            if major and style == 2:
                u, v = point(j*6, .87)
                r = max(2, int(.037*radius))
                draw.ellipse((u-r, v-r, u+r, v+r), fill=ink)
            else:
                draw.line([point(j*6, .96), point(j*6, .86 if major else .92)],
                          fill=ink, width=max(1, round(radius*(.022 if major else .008))))
        if style in (0, 1):
            for j in range(12):
                text = str(j or 12) if style == 0 else ROMAN[j]
                size = round(radius * (.21 if style == 0 else .146))
                f = font(name, size)
                if f.getlength(text) > radius*.36:
                    f = font(name, int(size*radius*.36/f.getlength(text)))
                draw.text(point(j*30, .72), text, fill=ink, font=f, anchor="mm")

    def hand(angle, length, width, color):
        shape = rng.randrange(3)
        tail = rng.uniform(.02, .16)
        if shape == 0:
            vertices = [(-tail, -width*.5), (length*.65, -width), (length, 0),
                        (length*.65, width), (-tail, width*.5)]
        elif shape == 1:
            vertices = [(-tail, -width), (length, -width), (length, width), (-tail, width)]
        else:
            vertices = [(-tail, -width), (length, 0), (-tail, width)]
        pts = [point(angle, *v) for v in vertices]
        draw.polygon([(a+2, b+2) for a, b in pts], fill="#817a6d")
        draw.polygon(pts, fill=color)

    hour, minute = angles(h, m)
    palette = [ink, ink, "#9c3126" if face != "#20252b" else "#e6b96d"]
    hand(hour, rng.uniform(.43, .62), rng.uniform(.032, .070), rng.choice(palette))
    hand(minute, rng.uniform(.74, .94), rng.uniform(.014, .036), rng.choice(palette))
    if second:
        a = rng.uniform(0, 360)
        draw.line([point(a, -.20), point(a, .96)], fill=rng.choice(["#db3820", "#bc2815", ink]),
                  width=max(1, round(radius*.009)))
    circle(max(2, int(.051*radius)), ink)
    circle(max(1, int(.019*radius)), frame)
    src = np.float32([[0, 0], [639, 0], [639, 639], [0, 639]])
    rot = cv2.getRotationMatrix2D((320, 320), rng.uniform(-8, 8), 1)
    dst = cv2.transform(src[None], rot)[0] + gen.uniform(-22, 22, (4, 2)).astype(np.float32)
    pixels = cv2.warpPerspective(np.asarray(image), cv2.getPerspectiveTransform(src, dst),
                                 (SIDE, SIDE), borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < .40:
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k,k), np.float32)
        kernel[k//2] = 1
        kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k//2,k//2), rng.randrange(180), 1), (k,k))
        pixels = cv2.filter2D(pixels, -1, kernel/kernel.sum())
    alpha = rng.uniform(.80, 1.15)
    noise = gen.standard_normal((SIDE, SIDE), dtype=np.float32)*rng.uniform(1, 10)
    values = pixels.astype(np.float32)*alpha + (noise + 128*(1-alpha)+rng.uniform(-22,22))[:,:,None]
    return Image.fromarray(values.clip(0,255).astype(np.uint8)), h, m
