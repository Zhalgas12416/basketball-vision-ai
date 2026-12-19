"""Local-only crop audits. Never write private images outside the run."""
from PIL import Image, ImageDraw


def tile(patch, key, score, reason):
    # Yellow marks the complete torso. The inner frame marks the scoring region.
    image = patch.copy()
    w, h = image.size
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, w-1, h-1), outline="yellow")
    draw.rectangle((w//4, h//6, w-w//4-1, h-h//6-1),
                   outline="lime" if reason == "accepted" else "red")
    image.thumbnail((176, 112))
    result = Image.new("RGB", (180, 152), "#161b22")
    result.paste(image, ((180-image.width)//2, 2))
    text = f"frame {key[0]}  {key[1]}\n{score:.2f}  {reason}"
    ImageDraw.Draw(result).multiline_text((6, 118), text, fill="white")
    return result


def save_sheet(folder, tiles, page):
    sheet = Image.new("RGB", (900, 152*((len(tiles)+4)//5)))
    for i, image in enumerate(tiles):
        sheet.paste(image, (180*(i % 5), 152*(i//5)))
    sheet.save(folder/f"quality_{page:04}.png")
    tiles.clear()
