import numpy as np

COLORS = { "red": (255,0,0), "yellow": (255, 255,0),
           "green": (0,255,0), "cyan": (0,255,255), "blue": (0,0,255),
           "magenta": (255,0,255)}

SHAPES = ["circle", "square", "triangle"]

PAIRS =  [(color, shape) for shape in SHAPES for color in COLORS]

HELD_OUT = [("red", "triangle"), ("green", "circle"), ("blue", "square")]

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
    