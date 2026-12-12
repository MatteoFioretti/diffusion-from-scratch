"""Oracle for the synthetic dataset (Card 5 step 5): reads the two objects back out of an image.

The binding study (Card 8) grades every generated image with this module, so it must be right
on clean renders (check 10.5) and robust to the blur and colour drift of generated samples
(check 10.6), then validated on hand-labelled samples (check 9.4).

Pipeline for one image, uint8 (32, 32, 3):
    1. RGB -> HSV. Hue says WHICH colour a pixel is; saturation and value say WHETHER it is an
       object pixel at all (background is black: V = 0).
    2. Colour segmentation: every object pixel goes to the nearest of the 6 design hues
       (0, 60, ..., 300 degrees). Each hue with at least MIN_PIXELS pixels is one object.
    3. Shape: the object's mask is cropped to its bounding box, padded to a square, resized to
       16 x 16 and classified by a small CNN (circle / square / triangle).
    4. Objects are sorted by the x coordinate of their centroid: object 0 = left.

Why HSV and not RGB thresholds: a generated "red" pixel is rarely (255, 0, 0); it may be
(200, 30, 40), or darker at a blurred edge. Brightness and saturation change, but the hue
(the angle that says which channels dominate) stays near 0 degrees. One threshold per hue
then works for every shade, where RGB would need a separate box per colour and per brightness.

Known limitation, by design: two objects of the SAME colour are seen as one object (same hue
bin). Every valid caption has two different colours, so such an image is wrong anyway, and
the grade marks it wrong (fewer than 2 objects found).
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.data.synthetic import COLORS, COLOUR_NAMES, SHAPES, IMG, cached_mask

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "oracle_shape_cnn.pt"   # gitignored

HUES = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])   # design hue of each colour, COLOUR_NAMES order
S_MIN, V_MIN = 0.4, 0.5    # object pixel: saturated and bright enough (black background has V = 0)
# V_MIN = 0.5, not lower: at a blurred edge an object fades into black and its hue drifts
# (a magenta edge can read as blue). Those fringe pixels are dim, so a brightness cut removes them;
# at V_MIN = 0.35 they formed spurious 12-14 px "third objects" in 3% of degraded renders.
MIN_PIXELS = 12            # fewer pixels of one hue = noise, not an object (smallest object: ~32 px)
CROP = 16                  # side of the normalised mask fed to the shape classifier

assert [round(h) for h in HUES] == [0, 60, 120, 180, 240, 300] and len(COLOUR_NAMES) == 6


# ---------------------------------------------------------------------------------------------
# 1-2. Colour: RGB -> HSV, then segmentation by nearest hue
# ---------------------------------------------------------------------------------------------

def rgb_to_hsv(img):
    """uint8 (..., 3) RGB -> float (..., 3) HSV with H in degrees [0, 360), S and V in [0, 1].

    V = max channel; S = (max - min) / max; H = which channel is largest, plus how far the
    other two pull it, as an angle on the colour wheel (red 0, yellow 60, green 120, ...).
    """
    rgb = img.astype(np.float64) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    delta = mx - mn
    v = mx
    s = np.where(mx > 0, delta / np.where(mx > 0, mx, 1), 0.0)
    d = np.where(delta > 0, delta, 1.0)                       # avoid 0/0 on grey pixels (hue unused there)
    h = np.where(mx == r, ((g - b) / d) % 6,
        np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    h = np.where(delta > 0, h, 0.0)
    return np.stack([h % 360.0, s, v], axis=-1)


def segment_colours(img):
    """Object pixels of each design colour in one image.

    img: uint8 (32, 32, 3)
    returns: label int64 (32, 32): colour index 0..5 for object pixels, -1 for background
    """
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # circular distance to each design hue: |h - H| on a circle of 360 degrees
    dist = np.abs((h[..., None] - HUES + 180.0) % 360.0 - 180.0)           # (32, 32, 6)
    label = dist.argmin(-1)
    label[(s < S_MIN) | (v < V_MIN)] = -1
    return label


def mask_to_crop(mask):
    """Binary object mask (32, 32) -> float (CROP, CROP): bounding box, padded square, resized.

    Normalising position and size means the classifier only ever sees the outline of the shape,
    whatever its size (8-11 px) or place in the image.
    """
    rows, cols = np.nonzero(mask)
    box = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1].astype(np.float32)
    hgt, wid = box.shape
    side = max(hgt, wid)
    square = np.zeros((side, side), dtype=np.float32)          # pad the short side, keep it centred
    top, left = (side - hgt) // 2, (side - wid) // 2
    square[top:top + hgt, left:left + wid] = box
    t = torch.from_numpy(square)[None, None]                   # (1, 1, side, side)
    return F.interpolate(t, size=(CROP, CROP), mode="bilinear", align_corners=False)[0, 0].numpy()


def find_objects(img):
    """Colour segmentation of one image -> list of objects, largest first (before ordering).

    Each object: dict(colour=index, n=pixel count, cx=centroid column, crop=(CROP, CROP) float).
    """
    label = segment_colours(img)
    objects = []
    for c in range(len(COLOUR_NAMES)):
        mask = label == c
        n = int(mask.sum())
        if n >= MIN_PIXELS:
            cx = float(np.nonzero(mask)[1].mean())
            objects.append(dict(colour=c, n=n, cx=cx, crop=mask_to_crop(mask)))
    return sorted(objects, key=lambda o: -o["n"])


# ---------------------------------------------------------------------------------------------
# 3. Shape: a small CNN on the normalised mask
# ---------------------------------------------------------------------------------------------

class ShapeCNN(nn.Module):
    """(B, 1, 16, 16) mask crops -> (B, 3) logits over SHAPES. About 24k parameters."""

    def __init__(self, n_classes=len(SHAPES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 16 -> 8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 8 -> 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def degrade(images, rng, sigma=(0.5, 1.0), noise=(0.02, 0.08), drift=0.12):
    """Make clean renders look more like generated samples (check 10.6 and classifier training).

    Per image: Gaussian blur with sigma ~ U(sigma), per-channel colour drift ~ U(-drift, drift),
    then pixel noise with std ~ U(noise), all on the [0, 1] scale, clipped back to uint8.

    images: uint8 (N, 32, 32, 3) -> uint8 (N, 32, 32, 3)
    """
    n = len(images)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0          # (N, 3, 32, 32)
    sig = torch.from_numpy(rng.uniform(*sigma, size=n)).float()
    k = torch.arange(-3, 4).float()                                           # 7-tap kernels
    kern = torch.exp(-k[None] ** 2 / (2 * sig[:, None] ** 2))
    kern = kern / kern.sum(1, keepdim=True)                                   # (N, 7), one 1-D kernel per image
    # separable blur: rows then columns, each image with its own kernel (groups = N * 3 channels)
    w = kern.repeat_interleave(3, 0)                                          # (3N, 7)
    y = x.reshape(1, 3 * n, IMG, IMG)
    y = F.conv2d(y, w[:, None, None, :], padding=(0, 3), groups=3 * n)
    y = F.conv2d(y, w[:, None, :, None], padding=(3, 0), groups=3 * n)
    y = y.reshape(n, 3, IMG, IMG)
    y = y + torch.from_numpy(rng.uniform(-drift, drift, size=(n, 3, 1, 1))).float()
    std = torch.from_numpy(rng.uniform(*noise, size=(n, 1, 1, 1))).float()
    y = y + std * torch.from_numpy(rng.standard_normal((n, 3, IMG, IMG))).float()
    y = (y.clamp(0, 1) * 255).round().to(torch.uint8)
    return y.permute(0, 2, 3, 1).numpy()


def single_object_renders(n, rng):
    """n images with ONE object each: random colour, shape, size 7..12, position. For the classifier.

    Sizes go one pixel beyond the dataset's 8..11 on each side, so the classifier is not tuned
    to the exact training range of the diffusion data. All 18 colour-shape pairs appear: the
    classifier sees only the mask, never the colour, so this does not leak the held-out pairs
    into the diffusion model's training data.
    returns: images uint8 (n, 32, 32, 3), shape labels int64 (n,)
    """
    images = np.zeros((n, IMG, IMG, 3), dtype=np.uint8)
    labels = rng.integers(0, len(SHAPES), size=n)
    colours = rng.integers(0, len(COLOUR_NAMES), size=n)
    sizes = rng.integers(7, 12, size=n, endpoint=True)
    for k in range(n):
        size = int(sizes[k])
        x, y = rng.integers(1, IMG - 1 - size, size=2, endpoint=True)
        images[k, y:y + size, x:x + size][cached_mask(SHAPES[labels[k]], size)] = COLORS[COLOUR_NAMES[colours[k]]]
    return images, labels.astype(np.int64)


def crops_for_training(images, labels):
    """Segment each single-object image and keep its largest object's crop (CROP x CROP)."""
    crops, keep = [], []
    for k, img in enumerate(images):
        objs = find_objects(img)
        if objs:
            crops.append(objs[0]["crop"])
            keep.append(k)
    return np.stack(crops)[:, None], labels[keep]                              # (M, 1, 16, 16), (M,)


def train_shape_classifier(n=40_000, epochs=10, seed=0, frac_degraded=0.5, path=CHECKPOINT, verbose=True):
    """Train ShapeCNN on single-object renders (half of them degraded), save it, return it.

    Seeded end to end (numpy rng for the data, torch.manual_seed for init and batches):
    the same call gives the same weights on the same machine. Takes 1-2 minutes on a CPU.
    10 epochs, not fewer: blurred circles look like squares, and that boundary needs the extra training.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    images, labels = single_object_renders(n, rng)
    idx = rng.random(n) < frac_degraded
    images[idx] = degrade(images[idx], rng)
    x, y = crops_for_training(images, labels)
    x, y = torch.from_numpy(x), torch.from_numpy(y)

    model = ShapeCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        perm = torch.randperm(len(x))
        total, correct = 0.0, 0
        for i in range(0, len(x), 256):
            b = perm[i:i + 256]
            logits = model(x[b])
            loss = F.cross_entropy(logits, y[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
            correct += (logits.argmax(1) == y[b]).sum().item()
        if verbose:
            print(f"epoch {epoch + 1}/{epochs}: loss {total / len(x):.4f}, train acc {correct / len(x):.4f}")

    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=model.state_dict(), seed=seed, n=n, epochs=epochs), path)
    return model.eval()


# ---------------------------------------------------------------------------------------------
# 4. The oracle: images -> two objects each, and grading against the ground truth
# ---------------------------------------------------------------------------------------------

class Oracle:
    """Reads (colour, shape) of the left and right object from 32x32 RGB images.

    oracle = Oracle.load()            # trains and saves the shape CNN on first use
    pred = oracle.predict(images)     # images uint8 (N, 32, 32, 3)
    """

    def __init__(self, model):
        self.model = model.eval()

    @classmethod
    def load(cls, path=CHECKPOINT):
        """Load the saved shape classifier, or train it (seeded) if the checkpoint is missing."""
        if Path(path).exists():
            model = ShapeCNN()
            model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
            return cls(model)
        print(f"{path} not found: training the shape classifier (about a minute on CPU)")
        return cls(train_shape_classifier(path=path))

    @torch.no_grad()
    def predict(self, images):
        """images uint8 (N, 32, 32, 3) -> dict of numpy arrays.

        n_found (N,)   number of objects found (colours with >= MIN_PIXELS pixels)
        colour  (N, 2) colour index of the left and right object, -1 if missing
        shape   (N, 2) shape index, -1 if missing
        cx      (N, 2) centroid column, nan if missing
        With more than 2 objects found, the 2 largest are kept, then ordered left to right.
        """
        n = len(images)
        out = dict(n_found=np.zeros(n, dtype=np.int64),
                   colour=np.full((n, 2), -1, dtype=np.int64),
                   shape=np.full((n, 2), -1, dtype=np.int64),
                   cx=np.full((n, 2), np.nan))
        crops, where = [], []
        for k, img in enumerate(images):
            objs = find_objects(img)
            out["n_found"][k] = len(objs)
            for slot, o in enumerate(sorted(objs[:2], key=lambda o: o["cx"])):    # left to right
                out["colour"][k, slot] = o["colour"]
                out["cx"][k, slot] = o["cx"]
                crops.append(o["crop"])
                where.append((k, slot))
        if crops:
            x = torch.from_numpy(np.stack(crops)[:, None])
            pred = torch.cat([self.model(x[i:i + 1024]).argmax(1) for i in range(0, len(x), 1024)]).numpy()
            for (k, slot), s in zip(where, pred):
                out["shape"][k, slot] = s
        return out


def grade(pred, colour, shape):
    """Compare oracle predictions with the ground truth (or with the caption's attributes).

    pred: output of Oracle.predict; colour, shape: int (N, 2) true indices, object 0 = left
    returns dict of bool arrays:
        object_correct (N, 2): right colour AND right shape at that position
        image_correct  (N,):   exactly 2 objects found and both correct (the binding-study metric)
        swapped        (N,):   2 objects, colours in the right places but the two shapes exchanged:
                               the binding failure ("blue square, red circle" for "red square, blue circle")
    """
    colour, shape = np.asarray(colour), np.asarray(shape)
    object_correct = (pred["colour"] == colour) & (pred["shape"] == shape)
    two = pred["n_found"] == 2
    image_correct = two & object_correct.all(1)
    swapped = (two & (pred["colour"] == colour).all(1)
               & (pred["shape"][:, 0] == shape[:, 1]) & (pred["shape"][:, 1] == shape[:, 0]))
    return dict(object_correct=object_correct, image_correct=image_correct, swapped=swapped)
