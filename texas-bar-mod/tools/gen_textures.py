#!/usr/bin/env python3
"""Generates all PNG textures of the Texas Bar mod (pure Python, no dependencies).

Usage:  python3 tools/gen_textures.py
Output: src/main/resources/assets/texasbar/textures/{item,block,gui}/*.png

Every sprite is a 16x16 grid of characters; each character is looked up in the palette of
the sprite ('.' is always transparent). The raw snacks reuse the shapes of the cooked ones
with a different palette.
"""
import os
import struct
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "src", "main", "resources", "assets", "texasbar", "textures")
TRANSPARENT = (0, 0, 0, 0)

BEER = {
    "K": (56, 34, 14, 255),      # outline
    "W": (255, 255, 255, 255),   # foam
    "w": (214, 222, 232, 255),   # foam shade
    "L": (255, 216, 96, 255),    # beer light
    "B": (244, 180, 40, 255),    # beer
    "b": (206, 134, 22, 255),    # beer dark
    "G": (226, 240, 246, 255),   # glass highlight
    "g": (176, 200, 214, 255),   # glass
}

WHISKEY = {
    "K": (44, 30, 20, 255),
    "G": (206, 226, 236, 255),
    "g": (160, 186, 200, 255),
    "W": (255, 255, 255, 255),
    "I": (250, 226, 180, 255),   # ice
    "i": (232, 196, 140, 255),
    "A": (214, 124, 32, 255),    # amber
    "a": (168, 88, 20, 255),
}

TEA = {
    "K": (48, 30, 18, 255),
    "G": (206, 226, 236, 255),
    "g": (160, 186, 200, 255),
    "W": (255, 255, 255, 255),
    "L": (226, 150, 70, 255),    # tea light
    "T": (196, 110, 44, 255),    # tea
    "t": (156, 80, 28, 255),     # tea dark
    "Y": (255, 232, 90, 255),    # lemon
    "y": (240, 190, 40, 255),
    "R": (214, 48, 48, 255),     # straw
    "r": (160, 28, 28, 255),
}

SWEET_TEA = {
    "K": (48, 30, 18, 255),
    "G": (206, 226, 236, 255),
    "g": (160, 186, 200, 255),
    "W": (255, 255, 255, 255),
    "L": (246, 178, 84, 255),    # tea light
    "T": (222, 134, 52, 255),    # tea
    "t": (184, 100, 36, 255),    # tea dark
}

NACHOS = {
    "K": (60, 40, 20, 255),
    "L": (255, 232, 140, 255),   # chip light
    "Y": (250, 206, 84, 255),    # chip
    "y": (214, 160, 48, 255),    # chip shade
    "R": (214, 52, 40, 255),     # salsa
    "P": (236, 236, 240, 255),   # plate
    "p": (190, 192, 200, 255),
}

BURGER = {
    "K": (58, 34, 16, 255),
    "L": (240, 182, 96, 255),    # bun light
    "B": (222, 150, 62, 255),    # bun
    "b": (184, 112, 40, 255),    # bun dark
    "s": (255, 240, 200, 255),   # sesame
    "G": (104, 176, 56, 255),    # lettuce
    "g": (70, 130, 40, 255),
    "R": (220, 60, 48, 255),     # tomato
    "Y": (255, 204, 60, 255),    # cheese
    "M": (120, 68, 38, 255),     # patty
    "m": (88, 48, 26, 255),
}

RIBS = {
    "K": (52, 26, 14, 255),
    "L": (214, 120, 64, 255),    # glaze
    "M": (176, 78, 40, 255),     # meat
    "m": (134, 54, 28, 255),
    "W": (240, 232, 214, 255),   # bone
    "w": (200, 190, 170, 255),
}

DOLLAR = {
    "K": (24, 62, 30, 255),
    "G": (112, 196, 96, 255),
    "g": (78, 158, 70, 255),
    "D": (30, 84, 40, 255),
}

WOOD = {
    "K": (40, 24, 12, 255),      # outline / deep shadow
    "D": (88, 54, 28, 255),      # dark wood
    "M": (124, 78, 40, 255),     # mid wood
    "L": (158, 104, 56, 255),    # light wood
    "H": (188, 132, 76, 255),    # highlight
    "B": (212, 172, 72, 255),    # brass
    "b": (160, 122, 44, 255),
}


def swap(palette, changes):
    """Returns a copy of the palette with some colours replaced."""
    result = dict(palette)
    result.update(changes)
    return result


RAW_NACHOS = swap(NACHOS, {
    "L": (248, 232, 186, 255),
    "Y": (232, 208, 150, 255),
    "y": (200, 172, 116, 255),
    "R": (120, 172, 72, 255),    # guacamole instead of salsa
})

RAW_BURGER = swap(BURGER, {
    "M": (206, 104, 100, 255),   # raw patty
    "m": (168, 72, 72, 255),
})

RAW_RIBS = swap(RIBS, {
    "L": (240, 176, 168, 255),
    "M": (224, 138, 128, 255),
    "m": (188, 100, 96, 255),
})

SPRITES = {
    "beer": (BEER, [
        "................",
        "...KKKKKKK......",
        "..KWWWWWWWK.....",
        "..KWWwwwwwWK....",
        "..KwwwwwwwWK....",
        "..KLLBBBBBK.KKK.",
        "..KLGBBBBBK...K.",
        "..KLGBBBBBK...K.",
        "..KLGBBBBBK...K.",
        "..KLGBBBBBK...K.",
        "..KLGBBBBBK.KKK.",
        "..KBBBBBBBK.....",
        "..KbBBBBBbK.....",
        "..KbbbbbbbK.....",
        "..KKKKKKKKK.....",
        "................",
    ]),
    "whiskey": (WHISKEY, [
        "................",
        "................",
        "..KKKKKKKKKKKK..",
        "..KGGGGGGGGGGK..",
        "..KGWGGGGGGGGK..",
        "..KGGIIIGGGGGK..",
        "..KGIIAAIIGGGK..",
        "..KAAAIAAIIAAK..",
        "..KAAAAAAAAAAK..",
        "..KAaAAAAAAaAK..",
        "..KaaAAAAAAaaK..",
        "..KggggggggggK..",
        "..KKKKKKKKKKKK..",
        "................",
        "................",
        "................",
    ]),
    "texas_tea": (TEA, [
        "................",
        "........RR......",
        "........Rr......",
        "........Rr.KK...",
        "...KKKKKRrKYYK..",
        "...KGGGGRrKYyK..",
        "...KGWGGGGKKK...",
        "...KLLTTTGgK....",
        "...KLTTTTtgK....",
        "...KTTTTttgK....",
        "...KttttttgK....",
        "...KttttttgK....",
        "...KttttttgK....",
        "...KggggggGK....",
        "...KKKKKKKKK....",
        "................",
    ]),
    "nachos": (NACHOS, [
        "................",
        "................",
        "....KK....KK....",
        "...KLLK..KLLK...",
        "..KLYyKKKLYyK...",
        "..KYYyKLYYYyK...",
        "...KYYyKYYyK....",
        "..KKKYYyKYYKK...",
        ".KLLKKYYRRRKYK..",
        ".KLYyKRRRRRKYK..",
        ".KKKKKKKKKKKKKK.",
        "KPPPPPPPPPPPPPPK",
        ".KppppppppppppK.",
        "..KKKKKKKKKKKK..",
        "................",
        "................",
    ]),
    "burger": (BURGER, [
        "................",
        ".....KKKKKK.....",
        "...KKLLLLLLKK...",
        "..KLsLLLLsLLLK..",
        "..KLLLLLLLLsLK..",
        "..KBsLLLLLLBBK..",
        "..KBBBBBBBBBBK..",
        "..KGGGGGGGGGGK..",
        "..KgGGGGGGGgGK..",
        "..KRRRRRRRRRRK..",
        "..KYYYYYYYYYYK..",
        "..KMMMMMMMMMMK..",
        "..KmMMMMMMMMmK..",
        "..KbbbbbbbbbbK..",
        "..KKKKKKKKKKKK..",
        "................",
    ]),
    "ribs": (RIBS, [
        "................",
        "................",
        "...KKKKKKKK.....",
        "..KLLMMMMMMKK...",
        "..KLMMmMMmMMK...",
        "..KMMMMMMMMMMKK.",
        "..KMmMMmMMmMMWK.",
        "..KMMMMMMMMMMWWK",
        "..KMmMMmMMmMMWK.",
        "..KMMMMMMMMMKK..",
        "..KmmmmmmmmmK...",
        "..KKKKKKKKKKK...",
        "................",
        "................",
        "................",
        "................",
    ]),
    "sweet_tea": (SWEET_TEA, [
        "................",
        "................",
        "................",
        "................",
        "...KKKKKKKKK....",
        "...KGGGGGGGGK...",
        "...KGWGGGGGGK...",
        "...KGGGGGGGGK...",
        "...KLLTTTTTGK...",
        "...KLTTTTTtgK...",
        "...KTTTTTttgK...",
        "...KtttttttgK...",
        "...KtttttttgK...",
        "...KgggggggGK...",
        "...KKKKKKKKKK...",
        "................",
    ]),
    "dollar": (DOLLAR, [
        "................",
        "................",
        ".KKKKKKKKKKKKKK.",
        ".KGGGGGGGGGGGGK.",
        ".KGgGGGGDGGGGgK.",
        ".KGGGGDDDDDGGGK.",
        ".KGGGDGDGDGGGGK.",
        ".KGGGGDDDGGGGGK.",
        ".KGGGGGGDDGGGGK.",
        ".KGGGDGDGDGGGGK.",
        ".KGGGGDDDDDGGGK.",
        ".KGGGGGGDGGGGGK.",
        ".KGgGGGGGGGGgGK.",
        ".KGGGGGGGGGGGGK.",
        ".KKKKKKKKKKKKKK.",
        "................",
    ]),
    "raw_nachos": (RAW_NACHOS, None),   # filled in below
    "raw_burger": (RAW_BURGER, None),
    "raw_ribs": (RAW_RIBS, None),
}
SPRITES["raw_nachos"] = (RAW_NACHOS, SPRITES["nachos"][1])
SPRITES["raw_burger"] = (RAW_BURGER, SPRITES["burger"][1])
SPRITES["raw_ribs"] = (RAW_RIBS, SPRITES["ribs"][1])

BLOCKS = {
    # Rows 0-2 are the edge of the counter top, rows 3-15 the front of the cabinet.
    "bar_counter_side": (WOOD, [
        "KKKKKKKKKKKKKKKK",
        "HHHHHHHHHHHHHHHH",
        "MMMMMMMMMMMMMMMM",
        "KKKKKKKKKKKKKKKK",
        "KDDDDDDDDDDDDDDK",
        "KDDDDDDDDDDDDDDK",
        "KDDDMMLDDDMMMLDK",
        "KDDDMMLDDDMMMLDK",
        "KDDDMMLDDDMMMLDK",
        "KDDDMMLDDDMMMLDK",
        "KDDDMMLDDDMMMLDK",
        "KDDDMMLDDDMMMLDK",
        "KDDLLLLLDDLLLLDK",
        "KDDDDDDDDDDDDDDK",
        "KBBBBBBBBBBBBBBK",
        "KKKKKKKKKKKKKKKK",
    ]),
    "bar_counter_top": (WOOD, [
        "KKKKKKKKKKKKKKKK",
        "KLLLLLLLLLLLLLLK",
        "KLMMMMMMMDMMMMMK",
        "KLMMMMMMMDMMMMMK",
        "KDDDDDDDDDDDDDDK",
        "KLLLLLLLLLLLLLLK",
        "KMMMDMMMMMMMMMMK",
        "KMMMDMMMMMMMMMMK",
        "KDDDDDDDDDDDDDDK",
        "KLLLLLLLLLLLLLLK",
        "KLMMMMMMMDMMMMMK",
        "KLMMMMMMMDMMMMMK",
        "KDDDDDDDDDDDDDDK",
        "KLLLLLLLLLLLLLLK",
        "KMMMMMMMDMMMMMMK",
        "KKKKKKKKKKKKKKKK",
    ]),
}


def write_png(path, width, height, pixels):
    raw = bytearray()
    for row in pixels:
        raw.append(0)
        for r, g, b, a in row:
            raw.extend((r, g, b, a))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(png)


def grid(name, palette, rows):
    assert len(rows) == 16, "%s: expected 16 rows, got %d" % (name, len(rows))
    pixels = []
    for y, row in enumerate(rows):
        assert len(row) == 16, "%s row %d: expected 16 columns, got %d (%r)" % (name, y, len(row), row)
        pixels.append([TRANSPARENT if ch == "." else palette[ch] for ch in row])
    return pixels


def sprite(name):
    palette, rows = SPRITES[name]
    return grid(name, palette, rows)


def block(name):
    palette, rows = BLOCKS[name]
    return grid(name, palette, rows)


def bar_menu():
    """Background of the bar menu: a wooden frame with a dark header and a light panel.

    The slots are not part of the texture; the screen draws them at the real slot positions.
    """
    width, height = 176, 240
    frame_dark = (58, 36, 20, 255)
    frame = (104, 66, 36, 255)
    frame_light = (132, 88, 50, 255)
    header = (74, 46, 26, 255)
    header_light = (96, 62, 36, 255)
    panel = (198, 198, 198, 255)
    light = (255, 255, 255, 255)
    dark = (85, 85, 85, 255)
    pixels = [[panel for _ in range(width)] for _ in range(height)]

    for y in range(height):
        for x in range(width):
            edge = min(x, y, width - 1 - x, height - 1 - y)
            if edge == 0:
                pixels[y][x] = frame_dark
            elif edge == 1:
                pixels[y][x] = frame_light
            elif edge == 2:
                pixels[y][x] = frame

    # Header (rows 3-24): the title and the open/closed switch.
    for y in range(3, 25):
        for x in range(3, width - 3):
            pixels[y][x] = header
    for x in range(3, width - 3):
        pixels[3][x] = header_light
        pixels[24][x] = frame_dark

    # Separators below the stock row and above the player inventory.
    for x in range(5, width - 5):
        pixels[45][x] = dark
        pixels[46][x] = light
        pixels[163][x] = dark
        pixels[164][x] = light
    return width, height, pixels


def main():
    for name in SPRITES:
        write_png(os.path.join(OUT, "item", name + ".png"), 16, 16, sprite(name))
    for name in BLOCKS:
        write_png(os.path.join(OUT, "block", name + ".png"), 16, 16, block(name))
    width, height, pixels = bar_menu()
    write_png(os.path.join(OUT, "gui", "bar_menu.png"), width, height, pixels)
    print("Textures written to", OUT)


if __name__ == "__main__":
    main()
