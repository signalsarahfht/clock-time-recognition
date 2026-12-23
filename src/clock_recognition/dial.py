"""Deterministic RGB dial crop shared by training, evaluation and inference."""

import cv2
import numpy as np

VERSION = "hough_v1"
MARGIN = 0.12  # fraction of diameter on each side


def detect(gray):
    """Return the best circle in preview coordinates, or None."""
    cv2.setNumThreads(1)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    short = min(gray.shape)
    if short < 24 or gray.std() < 3:
        return None
    options = dict(minDist=max(12, short // 12), minRadius=max(8, short // 35),
                   maxRadius=int(short * 0.56))
    candidates = []
    for method, dp, high, threshold in [(cv2.HOUGH_GRADIENT_ALT, 1.5, 160, 0.70),
                                        (cv2.HOUGH_GRADIENT, 1.2, 120, 29)]:
        circles = cv2.HoughCircles(gray, method, dp, param1=high, param2=threshold, **options)
        if circles is not None:
            candidates.extend((x, y, r, r, 0) for x, y, r in circles[0, :18])
    # Require a sustained rim around the circumference. Prefer concentric
    # edges, contrast between hands and face, and larger central candidates.
    edges = cv2.Canny(gray, 32, 85)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if len(contour) < 12 or cv2.contourArea(contour) < 160:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(contour)
        if (0.58 * b < a and 16 <= b <= short * 1.15
                and 0.86 < cv2.contourArea(contour) / (np.pi * a * b / 4) < 1.1):
            candidates.append((x, y, a / 2, b / 2, np.deg2rad(angle)))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    cosine, sine = np.cos(angles), np.sin(angles)
    height, width = gray.shape
    best, score = None, -1
    for x, y, a, r, angle in candidates:
        if min(x, y, width - x, height - y) < 0.65 * a:
            continue
        ca, sa = np.cos(angle), np.sin(angle)
        distances = np.linspace(0.15, 1.1, 64)[:, None]
        xx = np.rint(x + distances * (a*cosine*ca - r*sine*sa)).astype(int).clip(0, width - 1)
        yy = np.rint(y + distances * (a*cosine*sa + r*sine*ca)).astype(int).clip(0, height - 1)
        dx, dy = gx[yy, xx], gy[yy, xx]
        radial = np.abs(dx * (cosine*ca - sine*sa) + dy * (cosine*sa + sine*ca))
        profile = ((radial > 38) & (radial**2 > 0.78 * (dx*dx + dy*dy))).mean(axis=1)
        rim = profile[53:61].max()
        if rim < 0.45:
            continue
        center = np.hypot(x / width - 0.5, y / height - 0.5)
        face = gray[yy[5:43], xx[5:43]]
        contrast = min(1, face.std() / 40)
        quality = (rim + 0.4 * profile[39:52].max() + 0.75 * contrast
                   + 1.6 * a / short - 0.36 * center - 1.3 * profile[:35].mean())
        if quality > score:
            best, score = (float(x), float(y), float(r)), quality
    return best


def center_box(image):
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return left, top, left + side, top + side


def locate(image):
    """Return original pixel crop box and detected circle (None on fallback)."""
    w, h = image.size
    preview = image.convert("L")
    preview.thumbnail((640, 640))
    circle = detect(np.asarray(preview))
    if circle is None:
        return center_box(image), None
    x, y, r = (v * w / preview.width for v in circle)
    half = round(r * (1 + 2 * MARGIN))
    x, y = round(x), round(y)
    # PIL pads outside the original with black, preserving the square aspect.
    return (x - half, y - half, x + half, y + half), (x, y, round(r))


class DialCrop:
    """Cache only geometry for indexed, immutable dataset images."""

    def __call__(self, image):
        row = getattr(image, "_dial_box", None)
        if row is None:
            return image.crop(locate(image)[0])
        box = row.tolist()
        if box[2] <= box[0]:
            box = locate(image)[0]
            row.copy_(row.new_tensor(box))
        return image.crop(box)
