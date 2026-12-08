#!/usr/bin/env python3
"""Generates all PNG textures of the Texas Bar mod (pure Python, no dependencies).

Usage:  python3 tools/gen_textures.py
Output: src/main/resources/assets/texasbar/textures/{item,block,gui}/*.png
"""
import os
import struct
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "src", "main", "resources", "assets", "texasbar", "textures")

PALETTE = {
    ".": (0, 0, 0, 0),
    "k": (27, 27, 27, 255),       # outline
    "w": (255, 255, 255, 255),    # white
    "W": (220, 220, 220, 255),    # light gray
    "g": (125, 125, 125, 255),    # gray
    "G": (74, 74, 74, 255),       # dark gray
    "o": (232, 160, 32, 255),     # amber (beer)
    "y": (255, 208, 96, 255),     # light amber / chips
    "Y": (217, 164, 65, 255),     # dark chips
    "l": (207, 232, 245, 255),    # glass
    "b": (168, 101, 30, 255),     # whiskey
    "B": (122, 69, 18, 255),      # dark whiskey
    "r": (208, 48, 48, 255),      # red
    "z": (156, 31, 24, 255),      # dark red
    "R": (165, 82, 28, 255),      # tea
    "h": (224, 160, 96, 255),     # highlight
    "v": (111, 191, 90, 255),     # green
    "V": (63, 125, 51, 255),      # dark green
    "d": (44, 94, 42, 255),       # dark green glyph
    "c": (232, 224, 208, 255),    # cream
    "T": (217, 154, 78, 255),     # bun
    "t": (240, 192, 120, 255),    # bun light
    "m": (138, 75, 42, 255),      # patty
    "M": (94, 47, 24, 255),       # patty dark
    "q": (143, 45, 30, 255),      # bbq
    "Q": (200, 85, 58, 255),      # bbq glaze
    "x": (240, 234, 216, 255),    # bone
    "X": (201, 191, 165, 255),    # bone shade
}

SPRITES = {
    "beer": [
        "................",
        "....wwwww.......",
        "...wwwwwwww.....",
        "..wwwwwwwwww....",
        "..kkkkkkkkkk....",
        "..kooooooook....",
        "..koyooooookkk..",
        "..koyooooook.k..",
        "..koyooooook.k..",
        "..koyooooook.k..",
        "..koyooooookkk..",
        "..koooooooook...",
        "..kkkkkkkkkkk...",
        "................",
        "................",
        "................",
    ],
    "whiskey": [
        "................",
        "................",
        "................",
        "...kkkkkkkkkk...",
        "...kllllllllk...",
        "...klwwlllllk...",
        "...kllwwllllk...",
        "...kbbbbbbbbk...",
        "...kbBbbbbbbk...",
        "...kbbBbbbbbk...",
        "...kbbbbbbbbk...",
        "...kbbBbbbbbk...",
        "....kbbbbbbk....",
        "....kkkkkkkk....",
        "................",
        "................",
    ],
    "texas_tea": [
        "................",
        "..........rr....",
        ".........rr.....",
        "...kkkkkkkrk....",
        "...kllllllrk....",
        "...klllllllk....",
        "...kyykkllkk....",
        "...kyyykRRRk....",
        "...kyyykRRRk....",
        "...kkkkkRRRk....",
        "...kRRRRRRRk....",
        "...kRRhRRRRk....",
        "...kRRRRRRRk....",
        "....kRRRRRk.....",
        "....kkkkkkk.....",
        "................",
    ],
    "nachos": [
        "................",
        "................",
        "................",
        "......yy........",
        "....yyYYyy......",
        "...yYYyYYy..r...",
        "..yyYYyyYYyrr...",
        "..yYYyYYyYYrRr..",
        "..yyYYyyYYyrrr..",
        "..kkkkkkkkkkkk..",
        ".kcccccccccccck.",
        ".kcccccccccccck.",
        "..kkkkkkkkkkkk..",
        "................",
        "................",
        "................",
    ],
    "burger": [
        "................",
        "................",
        "....kkkkkkkk....",
        "...kTTTTTTTTk...",
        "..kTTtTTTtTTTk..",
        "..kTTTTTTTTTTk..",
        "..kvvvvvvvvvvk..",
        "..kVVVvVVVvVVk..",
        "..krrrrrrrrrrk..",
        "..kmmmmmmmmmmk..",
        "..kMMMMMMMMMMk..",
        "..kTTTTTTTTTTk..",
        "...kttttttttk...",
        "....kkkkkkkk....",
        "................",
        "................",
    ],
    "ribs": [
        "................",
        "................",
        "................",
        "..kkkkkkkkk.....",
        ".kqqqqqqqqqk....",
        ".kqQqqqQqqqkxx..",
        ".kqqqqqqqqqkxXx.",
        ".kqQqqqQqqqkxx..",
        ".kqqqqqqqqqkxx..",
        ".kqQqqqQqqqkxXx.",
        ".kqqqqqqqqqkxx..",
        "..kkkkkkkkkk....",
        "................",
        "................",
        "................",
        "................",
    ],
    "dollar": [
        "................",
        "................",
        "................",
        ".kkkkkkkkkkkkkk.",
        ".kvvvvvdvvvvvvk.",
        ".kvvvdddddvvvvk.",
        ".kvvvdvvvvdvvvk.",
        ".kvvvvdddvvvvvk.",
        ".kvvvvdvvddvvvk.",
        ".kvvvvdddvvvvvk.",
        ".kvvvdvvvvdvvvk.",
        ".kvvvdddddvvvvk.",
        ".kvvvvvdvvvvvvk.",
        ".kkkkkkkkkkkkkk.",
        "................",
        "................",
    ],
}


def write_png(path, width, height, pixels):
    """pixels: list of rows, each a list of (r, g, b, a)."""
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


def sprite(name):
    rows = SPRITES[name]
    assert len(rows) == 16, "%s: expected 16 rows, got %d" % (name, len(rows))
    pixels = []
    for y, row in enumerate(rows):
        assert len(row) == 16, "%s row %d: expected 16 columns, got %d (%r)" % (name, y, len(row), row)
        pixels.append([PALETTE[ch] for ch in row])
    return pixels


def counter_side():
    pixels = []
    for y in range(16):
        row = []
        for x in range(16):
            if y == 0:
                color = (118, 80, 42)
            elif y == 1:
                color = (92, 59, 31)
            elif y == 2:
                color = (61, 38, 18)
            elif y == 15:
                color = (110, 74, 38)
            else:
                color = (176, 122, 64)
                if x % 4 == 3 or y in (3, 14):
                    color = (143, 95, 46)
                if y in (5, 12) and x % 4 == 1:
                    color = (128, 128, 128)
            row.append(color + (255,))
        pixels.append(row)
    return pixels


def counter_top():
    pixels = []
    for y in range(16):
        row = []
        for x in range(16):
            border = x in (0, 15) or y in (0, 15)
            color = (138, 90, 48) if border else (107, 68, 35)
            if not border and y % 5 == 2 and 1 <= x <= 14:
                color = (92, 57, 28)
            row.append(color + (255,))
        pixels.append(row)
    return pixels


def bar_menu():
    width, height = 176, 222
    panel = (198, 198, 198, 255)
    light = (255, 255, 255, 255)
    dark = (85, 85, 85, 255)
    slot_bg = (139, 139, 139, 255)
    slot_dark = (55, 55, 55, 255)
    pixels = [[panel for _ in range(width)] for _ in range(height)]

    for x in range(width):
        pixels[0][x] = light
        pixels[height - 1][x] = dark
    for y in range(height):
        pixels[y][0] = light
        pixels[y][width - 1] = dark

    def slot(x, y):
        for i in range(18):
            pixels[y][x + i] = slot_dark
            pixels[y + 17][x + i] = light
            pixels[y + i][x] = slot_dark
            pixels[y + i][x + 17] = light
        for j in range(1, 17):
            for i in range(1, 17):
                pixels[y + j][x + i] = slot_bg

    # Stock row.
    for i in range(9):
        slot(7 + i * 18, 17)
    # Player inventory.
    for row in range(3):
        for col in range(9):
            slot(7 + col * 18, 143 + row * 18)
    for col in range(9):
        slot(7 + col * 18, 197)

    # Separator above the player inventory.
    for x in range(6, width - 6):
        pixels[141][x] = dark
        pixels[142][x] = light
    # Header underline.
    for x in range(6, width - 6):
        pixels[35][x] = (170, 170, 170, 255)
    return width, height, pixels


def main():
    for name in SPRITES:
        write_png(os.path.join(OUT, "item", name + ".png"), 16, 16, sprite(name))
    write_png(os.path.join(OUT, "block", "bar_counter_side.png"), 16, 16, counter_side())
    write_png(os.path.join(OUT, "block", "bar_counter_top.png"), 16, 16, counter_top())
    width, height, pixels = bar_menu()
    write_png(os.path.join(OUT, "gui", "bar_menu.png"), width, height, pixels)
    print("Textures written to", OUT)


if __name__ == "__main__":
    main()
