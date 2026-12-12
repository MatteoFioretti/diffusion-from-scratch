import numpy as np

COLORS = { "red": (255,0,0), "yellow": (255, 255,0),
           "green": (0,255,0), "cyan": (0,255,255), "blue": (0,0,255),
           "magenta": (255,0,255)}

SHAPES = ["circle", "square", "triangle"]

PAIRS =  [(color, shape) for shape in SHAPES for color in COLORS]

HELD_OUT = {("red", "triangle"), ("green", "circle"), ("blue", "square")}

def all_combos():
    combos = []
    for p1 in PAIRS:
        col1, shape1 = p1
        for p2 in PAIRS:
            col2, shape2 = p2
            if (col1 != col2) and (shape1 != shape2):
                combos.append((p1,p2)) 
    return combos

train_combos = [combo for combo in all_combos() if combo[0] not in HELD_OUT and combo[1] not in HELD_OUT]

heldout_combos = [combo for combo in all_combos() if combo[0] in HELD_OUT or combo[1]  in HELD_OUT]

def shape_mask(shape: str, size: int):
    if shape == "square":  
        return np.ones((size, size), dtype=bool)
    
    elif shape == "circle":
        circle = np.zeros((size, size), dtype=bool)
        centre = size/2
        radius = size/2
        rows, cols = size, size
        for row in range(rows):
            for col in range(cols):
                dist = (row + 0.5 - centre)**2 + (col + 0.5  - centre)**2
                if dist < radius**2:
                    circle[row][col] = 1
        return circle  
    
    elif shape == "triangle": 
        triangle = np.zeros((size, size), dtype=bool)
        centre = size/2
        rows, cols = size, size
        for row in range(rows):
            y = row + 0.5
            for col in range(cols):
                if abs(col + 0.5 - centre) <= y/2:
                    triangle[row][col] = 1
        return triangle
    
    else:                   
        raise ValueError("invalid shape")


def sample_layout(rng, size1, size2):
    x1 = rng.integers(1, 31 - size1 - 3 -size2, endpoint=True)
    x2 = rng.integers(x1 + size1 + 3, 31 - size2, endpoint=True)
    y1 = rng.integers(1, 31 - size1, endpoint=True)
    y2 = rng.integers(1, 31 - size2, endpoint=True)
    return (x1, y1), (x2, y2)


IMG = 32                      # canvas side, px
SIZE_MIN, SIZE_MAX = 8, 11    # object side / diameter, inclusive


def render(combo, rng):
    """Draw one image of a combo ((c1, s1), (c2, s2)); object 1 is the left one.

    rng: np.random.Generator, shared with the caller so the dataset is reproducible
    returns: img   uint8 (32, 32, 3), black background
             attrs list of 2 dicts (left object first): colour, shape, x, y (top-left), size
    """
    (c1, s1), (c2, s2) = combo

    # 1. sizes, then positions (same rng for both)
    size1, size2 = (int(v) for v in rng.integers(SIZE_MIN, SIZE_MAX, size=2, endpoint=True))
    (x1, y1), (x2, y2) = sample_layout(rng, size1, size2)

    # 2. black canvas, then paint each object through its mask (rows = y, cols = x)
    img = np.zeros((IMG, IMG, 3), dtype=np.uint8)
    for colour, shape, x, y, size in ((c1, s1, x1, y1, size1), (c2, s2, x2, y2, size2)):
        mask = cached_mask(shape, size)                   # bool (size, size)
        img[y:y + size, x:x + size][mask] = COLORS[colour]  # window (size, size, 3), True pixels -> colour

    # 3. ground truth, in the same order as the caption
    attrs = [dict(colour=c, shape=s, x=int(x), y=int(y), size=int(sz))
             for c, s, x, y, sz in ((c1, s1, x1, y1, size1), (c2, s2, x2, y2, size2))]
    return img, attrs


def caption(combo):
    """Caption template from the design: object 1 is the left one."""
    (c1, s1), (c2, s2) = combo
    return f"a {c1} {s1} left of a {c2} {s2}"

from functools import lru_cache

@lru_cache(maxsize=None)
def cached_mask(shape, size):
    """shape_mask computed once per (shape, size) and reused: only 3 shapes x 4 sizes exist.

    The array is made read-only, so code that tries to modify a shared mask raises an error
    instead of silently corrupting every later image.
    """
    m = shape_mask(shape, size)
    m.flags.writeable = False
    return m


def generate_split(combos, n, seed):
    rng = np.random.default_rng(seed)
    colour_names = list(COLORS)
    images = np.zeros((n,32,32,3), dtype=np.uint8)
    colour = np.zeros((n,2), dtype=np.int64)
    shape = np.zeros((n,2), dtype=np.int64 )
    x = np.zeros((n,2), dtype=np.int64)
    y = np.zeros((n,2), dtype=np.int64)
    size = np.zeros((n,2), dtype=np.int64)   
    
    for k in range(n):
        combo = combos[rng.integers(0, len(combos))]
        img, attrs = render(combo, rng)
        images[k] = img
        for obj in range(2):
            colour[k, obj] = colour_names.index(attrs[obj]["colour"])
            shape[k, obj] = SHAPES.index(attrs[obj]["shape"])
            x[k, obj], y[k, obj], size[k, obj] = attrs[obj]["x"], attrs[obj]["y"], attrs[obj]["size"]

    return dict(images=images, colour=colour, shape=shape, x=x, y=y, size=size)

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"   # <repo>/data/synthetic (gitignored)

# split name -> (which combos, number of images, seed); fixed here so every run builds the same files
SPLITS = {
    "train":   ("train",   50_000, 0),
    "test":    ("train",    5_000, 1),
    "heldout": ("heldout",  5_000, 2),
}


def make_splits(out_dir=DATA_DIR):
    """Generate the three splits and save each to <out_dir>/<split>.npz. Returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pools = {"train": train_combos, "heldout": heldout_combos}
    paths = {}
    for name, (pool, n, seed) in SPLITS.items():
        d = generate_split(pools[pool], n, seed)
        paths[name] = out_dir / f"{name}.npz"
        np.savez_compressed(paths[name], **d)
    return paths

# ---------------------------------------------------------------------------------------------
# Loading (Card 5 step 3h) and captions (step 4)
# ---------------------------------------------------------------------------------------------

COLOUR_NAMES = list(COLORS)      # index <-> name, the order used in the saved `colour` arrays


def load_synthetic(split, root=DATA_DIR):
    """Load a saved split ready for diffusion, like load_mnist.

    split: "train", "test" or "heldout" (files written by make_splits)
    returns: images torch.float32 (N, 3, 32, 32) in [-1, 1], per channel: v / 127.5 - 1
             attrs  dict of torch.int64 (N, 2) tensors: colour, shape, x, y, size (object 0 = left)

    The uint8 -> float conversion happens BEFORE scaling: uint8 arithmetic wraps around at 255.
    Channels move to dim 1 (HWC on disk -> CHW for conv layers). Never flip these images:
    a horizontal flip would contradict "left of" in the caption.
    """
    import torch                                             # numpy-only module otherwise

    path = Path(root) / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run make_splits() first")
    with np.load(path) as d:
        arrays = {k: d[k] for k in d.files}
    images = torch.from_numpy(arrays.pop("images")).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    attrs = {k: torch.from_numpy(v) for k, v in arrays.items()}
    return images, attrs


def combo_from_indices(colour_row, shape_row):
    """((c1, s1), (c2, s2)) names from one image's index rows, e.g. colour[k], shape[k]."""
    return tuple((COLOUR_NAMES[int(c)], SHAPES[int(s)]) for c, s in zip(colour_row, shape_row))


def captions_from_indices(colour, shape):
    """Captions for a whole split, rebuilt from the stored (N, 2) index arrays.

    Captions are never stored: rebuilding them from the ground truth means they cannot disagree
    with the image. Card 6 encodes these strings with CLIP.
    """
    return [caption(combo_from_indices(c, s)) for c, s in zip(colour, shape)]


def parse_caption(text):
    """Inverse of caption: "a red square left of a blue circle" -> (("red", "square"), ("blue", "circle")).

    Strict on purpose: anything that is not exactly the template, with known colour and shape
    words, raises ValueError instead of returning a guess. Check 10.4 (round trip) relies on it.
    """
    words = text.strip().split()
    if (len(words) != 8 or words[0] != "a" or words[3:6] != ["left", "of", "a"]):
        raise ValueError(f"caption does not match 'a <colour> <shape> left of a <colour> <shape>': {text!r}")
    c1, s1, c2, s2 = words[1], words[2], words[6], words[7]
    for word, vocab, kind in ((c1, COLOUR_NAMES, "colour"), (c2, COLOUR_NAMES, "colour"),
                              (s1, SHAPES, "shape"), (s2, SHAPES, "shape")):
        if word not in vocab:
            raise ValueError(f"unknown {kind} {word!r} in caption {text!r}")
    return (c1, s1), (c2, s2)
