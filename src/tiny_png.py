"""Minimal grayscale PNG canvas using only the standard library.

A fallback for the toy illustration on synthetic data when matplotlib is not
installed. It draws lines, boxes and simple 3x5 pixel text, then writes a PNG.
"""
import struct
import zlib

# 3x5 glyphs, rows top to bottom, "1" means ink. Text is drawn in upper case.
GLYPHS = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110",
    ".": "000000000000010", ":": "000010000010000", "(": "001010010010001",
    ")": "100010010010100", "-": "000000111000000", "/": "001001010100100",
    ",": "000000000010100", "^": "010101000000000", "=": "000111000111000",
}


class Canvas:
    """White grayscale image with simple drawing helpers (0 is black, 255 is white)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, width=1):
        """Straight line by linear interpolation. dash > 0 gives a dashed line."""
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            if dash and (i // dash) % 2:
                continue
            x = round(x0 + (x1 - x0) * i / n)
            y = round(y0 + (y1 - y0) * i / n)
            for dx in range(width):
                for dy in range(width):
                    self.dot(x + dx, y + dy, v)

    def rect(self, x0, y0, x1, y1, v=0):
        self.line(x0, y0, x1, y0, v)
        self.line(x0, y1, x1, y1, v)
        self.line(x0, y0, x0, y1, v)
        self.line(x1, y0, x1, y1, v)

    def fill_rect(self, x0, y0, x1, y1, v=0):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.dot(x, y, v)

    def text(self, x, y, s, scale=2, v=0):
        """Draw text with the 3x5 font. Unknown characters are left blank."""
        for ch in s.upper():
            g = GLYPHS.get(ch)
            if g:
                for i, bit in enumerate(g):
                    if bit == "1":
                        r, c = divmod(i, 3)
                        for a in range(scale):
                            for b in range(scale):
                                self.dot(x + c * scale + b, y + r * scale + a, v)
            x += 4 * scale

    def save(self, path):
        """Write an 8-bit grayscale PNG."""
        rows = [b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w]) for y in range(self.h)]
        raw = b"".join(rows)

        def chunk(tag, data):
            body = tag + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)
