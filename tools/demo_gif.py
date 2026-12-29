"""Render docs/demo.gif from real command output.

uv run --with pillow python tools/demo_gif.py path/to/a/monospace.ttf
"""

import io
import os
import sys

from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.terminal_theme import DIMMED_MONOKAI
from rich.text import Text

import hf_stats_cli.main as cli

COMMANDS = [
    ["find", "--task", "text-generation", "--max-params", "10B", "--limit", "10"],
    ["pick", "Qwen/Qwen2.5-7B-Instruct", "--ram", "16", "--vram", "8"],
    ["Qwen/Qwen2.5-7B-Instruct"],
    ["compare", "Qwen/Qwen2.5-7B-Instruct", "openai-community/gpt2", "--days", "90"],
]
COLUMNS, ROWS, SIZE = 112, 34, 14
BG, FG = (16, 18, 22), (214, 218, 224)


def capture(args: list[str]) -> list[Text]:
    """Run the real CLI in this process, keeping its colours whatever the platform."""
    out = io.StringIO()

    def console(stderr: bool = False, highlight: bool = False) -> Console:
        return Console(file=io.StringIO() if stderr else out, width=COLUMNS, height=ROWS,
                       force_terminal=not stderr, color_system="truecolor", legacy_windows=False,
                       highlight=highlight)

    cli.Console = console
    cli.app(args, standalone_mode=False)
    return [Text.from_ansi(line) for line in out.getvalue().splitlines()]


def draw(lines: list[Text], font: ImageFont.FreeTypeFont) -> Image.Image:
    cell, height = font.getlength("M"), SIZE + 5
    image = Image.new("RGB", (round(cell * COLUMNS) + 32, height * ROWS + 28), BG)
    pen, console = ImageDraw.Draw(image), Console(width=COLUMNS)
    for row, line in enumerate(lines[:ROWS]):
        column = 0
        for segment in line.render(console):
            style = segment.style
            color = FG
            if style and style.color:
                color = tuple(style.color.get_truecolor(DIMMED_MONOKAI))
            if style and style.dim:
                color = tuple((c + b) // 2 for c, b in zip(color, BG, strict=True))
            for char in segment.text.rstrip("\n"):
                x, y = 16 + column * cell, 14 + row * height
                if char in "▁▂▃▄▅▆▇█":  # draw blocks ourselves so bars have no gaps
                    part = " ▁▂▃▄▅▆▇█".index(char) / 8
                    pen.rectangle((x, y + height * (1 - part), x + cell - 1, y + height - 1),
                                  fill=color)
                elif char != " ":
                    pen.text((x, y), char, font=font, fill=color)
                column += 1
    return image


def main() -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # show what everyone sees
    font = ImageFont.truetype(sys.argv[1], SIZE)
    frames: list[Image.Image] = []
    times: list[int] = []
    for args in COMMANDS:
        output = capture(args)
        command = "hf-stats " + " ".join(args)
        for end in range(0, len(command) + 1, 4):
            frames.append(draw([Text(f"$ {command[:end]}█")], font))
            times.append(60)
        frames.append(draw([Text(f"$ {command}", style="bold"), *output], font))
        times.append(4500)
    os.makedirs("docs", exist_ok=True)
    palette = max(frames, key=lambda f: len(f.getcolors(1 << 24))).quantize(48)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=times,
                   loop=0, optimize=True)


if __name__ == "__main__":
    main()
