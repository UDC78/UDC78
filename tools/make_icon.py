"""Иконка AeroCalc (packaging/aerocalc.ico и PNG для установщика). Запуск: python tools/make_icon.py"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PLANE = [(8, 36), (30, 30), (38, 10), (43, 10), (40, 30), (56, 27), (58, 31), (40, 36), (42, 50), (38, 52),
         (31, 38), (8, 40)]


def draw(n: int) -> Image.Image:
    k = 4                                                   # сглаживание: рисуем крупно и уменьшаем
    s = n * k
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([s * 0.03, s * 0.03, s * 0.97, s * 0.97], fill=(20, 48, 75, 255), outline=(63, 167, 255, 255),
              width=max(k, s // 40))
    d.polygon([(x / 64 * s, y / 64 * s) for x, y in PLANE], fill=(63, 167, 255, 255))
    return im.resize((n, n), Image.LANCZOS)


def main():
    out = ROOT / "packaging"
    big = draw(256)
    big.save(out / "aerocalc.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    draw(256).save(out / "aerocalc.png")
    # картинки мастера установки Inno Setup (BMP без прозрачности)
    side = Image.new("RGB", (164, 314), (11, 17, 24))
    side.paste(draw(120), (22, 40), draw(120))
    side.save(out / "wizard_side.bmp")
    small = Image.new("RGB", (55, 58), (255, 255, 255))
    small.paste(draw(52), (2, 3), draw(52))
    small.save(out / "wizard_small.bmp")
    print("готово:", out / "aerocalc.ico")


if __name__ == "__main__":
    main()
