# -*- coding: utf-8 -*-
"""
轻量 PPTX 预览渲染器（仅用于本项目的自检，不追求像素级还原）
把 shapes 按位置、填充、文字画到 PIL 图上，用来检查排版是否溢出/重叠。
"""
import os, sys
from pptx import Presentation
from pptx.util import Emu
from PIL import Image, ImageDraw, ImageFont
from pptx.enum.shapes import MSO_SHAPE_TYPE

_HERE = os.path.dirname(os.path.abspath(__file__))
FONT_R = os.path.join(_HERE, "assets", "NotoSansSC-Regular.otf")
FONT_B = FONT_R  # 只有 Regular 时用描边模拟粗体，避免中文变方块
EMU_IN = 914400
SCALE = 110  # px per inch

_font_cache = {}
def font(size_pt, bold=False):
    key = (round(size_pt), bold)
    if key in _font_cache:
        return _font_cache[key]
    px = max(6, int(size_pt * SCALE / 72))
    p = FONT_B if bold else FONT_R
    try:
        f = ImageFont.truetype(p, px)
    except Exception:
        f = ImageFont.truetype(FONT_R, px) if os.path.exists(FONT_R) else ImageFont.load_default()
    _font_cache[key] = f
    return f


def emu2px(v):
    return int(v / EMU_IN * SCALE)


def text_width(draw, s, f):
    bbox = draw.textbbox((0, 0), s, font=f)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def wrap(draw, text, f, maxw):
    """中英文混排的粗粒度换行"""
    out = []
    for para in text.split("\n"):
        if para == "":
            out.append("")
            continue
        cur = ""
        for ch in para:
            t = cur + ch
            w, _ = text_width(draw, t, f)
            if w > maxw and cur:
                out.append(cur)
                cur = ch
            else:
                cur = t
        out.append(cur)
    return out


def render(pptx_path, outdir):
    prs = Presentation(pptx_path)
    os.makedirs(outdir, exist_ok=True)
    SW, SH = emu2px(prs.slide_width), emu2px(prs.slide_height)
    paths = []
    for idx, slide in enumerate(prs.slides, 1):
        img = Image.new("RGB", (SW, SH), "white")
        d = ImageDraw.Draw(img)
        for sh in slide.shapes:
            try:
                x, y = emu2px(sh.left), emu2px(sh.top)
                w, h = emu2px(sh.width), emu2px(sh.height)
            except Exception:
                continue
            if sh.has_table:
                tbl = sh.table
                cy = y
                widths = [emu2px(c.width) for c in tbl.columns]
                for r, row in enumerate(tbl.rows):
                    rh = emu2px(row.height)
                    cx = x
                    for c, cell in enumerate(row.cells):
                        v = cell.text_frame.text
                        try:
                            fc = cell.fill.fore_color.rgb
                            fillc = (fc[0], fc[1], fc[2])
                        except Exception:
                            fillc = (255, 255, 255)
                        d.rectangle([cx, cy, cx + widths[c], cy + rh], fill=fillc,
                                    outline=(231, 229, 228))
                        size = 11.8
                        bold = (r == 0)
                        col = (255, 255, 255) if r == 0 else (68, 64, 60)
                        for pp in cell.text_frame.paragraphs:
                            if pp.runs:
                                rr = pp.runs[0]
                                if rr.font.size:
                                    size = rr.font.size.pt
                                bold = bool(rr.font.bold)
                                try:
                                    cc = rr.font.color.rgb
                                    col = (cc[0], cc[1], cc[2])
                                except Exception:
                                    pass
                        f = font(size, bold)
                        tw, th = text_width(d, v, f)
                        al = str(cell.text_frame.paragraphs[0].alignment)
                        tx = cx + 8
                        if "CENTER" in al:
                            tx = cx + (widths[c] - tw) // 2
                        elif "RIGHT" in al:
                            tx = cx + widths[c] - tw - 8
                        d.text((tx, cy + (rh - th) // 2 - 2), v, font=f, fill=col)
                        cx += widths[c]
                    cy += rh
                continue

            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    from io import BytesIO
                    im = Image.open(BytesIO(sh.image.blob)).convert("RGB")
                    im = im.resize((max(1, w), max(1, h)), Image.LANCZOS)
                    img.paste(im, (x, y))
                except Exception as e:
                    d.rectangle([x, y, x + w, y + h], outline="red")
                continue

            # 填充
            fill = None
            try:
                if sh.fill.type is not None and sh.fill.type == 1:
                    rgb = sh.fill.fore_color.rgb
                    fill = (rgb[0], rgb[1], rgb[2])
            except Exception:
                fill = None
            line = None
            try:
                if sh.line.color and sh.line.color.rgb is not None:
                    rgb = sh.line.color.rgb
                    line = (rgb[0], rgb[1], rgb[2])
            except Exception:
                line = None
            lw = 1
            try:
                if sh.line.width:
                    lw = max(1, int(sh.line.width.pt * SCALE / 72))
            except Exception:
                pass

            if fill or line:
                is_oval = "OVAL" in str(getattr(sh, "shape_type", ""))
                try:
                    geom = sh.element.spPr.find(
                        "{http://schemas.openxmlformats.org/drawingml/2006/main}prstGeom")
                    prst = geom.get("prst") if geom is not None else ""
                except Exception:
                    prst = ""
                if prst == "ellipse":
                    d.ellipse([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
                elif prst == "roundRect":
                    d.rounded_rectangle([x, y, x + w, y + h], radius=min(w, h) // 6,
                                        fill=fill, outline=line, width=lw)
                else:
                    d.rectangle([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
                if hasattr(sh, "text_frame") and sh.text_frame is not None:
                    pass

            # 文字
            if not sh.has_text_frame:
                continue
            tf = sh.text_frame
            cy = y + 2
            for p in tf.paragraphs:
                txt = "".join(r.text for r in p.runs)
                if not p.runs:
                    cy += 6
                    continue
                r0 = p.runs[0]
                size = r0.font.size.pt if r0.font.size else 18
                bold = bool(r0.font.bold)
                col = (0, 0, 0)
                try:
                    if r0.font.color and r0.font.color.rgb:
                        c = r0.font.color.rgb
                        col = (c[0], c[1], c[2])
                except Exception:
                    pass
                f = font(size, bold)
                ls = p.line_spacing if p.line_spacing else 1.2
                if isinstance(ls, float) or isinstance(ls, int):
                    lh = int(size * SCALE / 72 * ls)
                else:
                    lh = int(ls.pt * SCALE / 72)
                lines = wrap(d, txt, f, max(20, w))
                align = str(p.alignment)
                for ln in lines:
                    tw, th = text_width(d, ln, f)
                    tx = x
                    if "CENTER" in align:
                        tx = x + (w - tw) // 2
                    elif "RIGHT" in align:
                        tx = x + w - tw
                    _y = cy + (lh - th) // 2 - 1
                    if bold and FONT_B == FONT_R:
                        for dx in (-1, 0, 1):
                            d.text((tx + dx, _y), ln, font=f, fill=col)
                        d.text((tx, _y - 1), ln, font=f, fill=col)
                    else:
                        d.text((tx, _y), ln, font=f, fill=col)
                    cy += lh
        p = os.path.join(outdir, f"slide_{idx:02d}.png")
        img.save(p)
        paths.append(p)
    return paths


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "EEG-to-Music_组会通俗版.pptx"
    od = sys.argv[2] if len(sys.argv) > 2 else "preview"
    ps = render(src, od)
    print("rendered", len(ps), "slides ->", od)
