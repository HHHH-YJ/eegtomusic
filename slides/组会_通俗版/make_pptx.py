# -*- coding: utf-8 -*-
"""
生成组会通俗版 PPT（16:9，24 页，含演讲备注）
运行：python3 make_pptx.py
依赖：python-pptx, figures/*.png（先跑 make_figures.py）
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")

# ---------- 配色 ----------
INK = RGBColor(0x1C, 0x19, 0x17)
INK2 = RGBColor(0x44, 0x40, 0x3C)
MUTE = RGBColor(0x78, 0x71, 0x6C)
CREAM = RGBColor(0xFB, 0xFA, 0xF7)
PAPER = RGBColor(0xF3, 0xF0, 0xEA)
LINE = RGBColor(0xE7, 0xE5, 0xE4)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_L = RGBColor(0xFE, 0xF3, 0xC7)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_L = RGBColor(0xCC, 0xFB, 0xF1)
ROSE = RGBColor(0x9F, 0x12, 0x39)
ROSE_L = RGBColor(0xFF, 0xE4, 0xE6)
BLUE = RGBColor(0x1E, 0x40, 0xAF)
BLUE_L = RGBColor(0xDB, 0xEA, 0xFE)
PURPLE = RGBColor(0x6D, 0x28, 0xD9)
PURPLE_L = RGBColor(0xED, 0xE9, 0xFE)
GREEN = RGBColor(0x15, 0x80, 0x3D)
GREEN_L = RGBColor(0xDC, 0xFC, 0xE7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1C, 0x19, 0x17)

FONT = "Microsoft YaHei"
FONT_EN = "Consolas"

W, H = 13.333, 7.5  # 英寸

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)

# 关键：python-pptx 的默认模板是 4:3，直接改 width/height 会让
# <p:sldSz cx=.. cy=.. type="screen4x3"/> 的属性与尺寸自相矛盾，
# PowerPoint 会因此报“内容有问题”。这里把 type 一并改对。
from pptx.oxml.ns import qn as _qn
_sldSz = prs.part._element.find(_qn("p:sldSz"))
if _sldSz is not None:
    _sldSz.set("type", "screen16x9")

BLANK = prs.slide_layouts[6]


# =====================================================================
# 基础工具
# =====================================================================
def slide(bg_color=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = bg_color if bg_color is not None else CREAM
    bg.line.fill.background()
    bg.shadow.inherit = False
    # 移到最底层
    sp = bg._element
    sp.getparent().remove(sp)
    s.shapes._spTree.insert(2, sp)
    return s


def tb(s, x, y, w, h, text, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, line_spacing=1.35, font=FONT, space_after=0, italic=False):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0
    tf.margin_top = 0; tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = str(text).split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        r.font.name = font
        # 中文字体也设一遍
        rPr = r._r.get_or_add_rPr()
        ea = rPr.find(qn("a:ea"))
        if ea is None:
            ea = etree.SubElement(rPr, qn("a:ea"))
        ea.set("typeface", font)
        cs = rPr.find(qn("a:cs"))
        if cs is None:
            cs = etree.SubElement(rPr, qn("a:cs"))
        cs.set("typeface", font)
    return box


def rect(s, x, y, w, h, fill=None, line=None, lw=1.2, radius=None, shadow=False):
    shp_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = s.shapes.add_shape(shp_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        # radius 为圆角半径（英寸）
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
    # shadow.inherit = False 时 python-pptx 会自动写入空 <a:effectLst/>，
    # 不要再手动 append —— 否则同一元素出现两次，且破坏 spPr 的子元素顺序。
    shp.shadow.inherit = shadow
    shp.text_frame.word_wrap = True
    return shp


def picture(s, name, x, y, w=None, h=None):
    p = os.path.join(FIG, name)
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(p, Inches(x), Inches(y), **kw)


def head(s, eyebrow, title, num=None, accent=AMBER, tsize=29):
    """统一页眉"""
    txt_top = 0.42
    tb(s, 0.78, txt_top, 8.6, 0.32, eyebrow, size=13, color=accent, bold=True)
    tb(s, 0.78, txt_top + 0.34, 10.9, 0.7, title, size=tsize, color=INK, bold=True, line_spacing=1.15)
    # 细分割线
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.78), Inches(1.42), Inches(11.78), Pt(1.1))
    ln.line.fill.background()
    ln.fill.solid(); ln.fill.fore_color.rgb = LINE
    ln.shadow.inherit = False
    if num is not None:
        tb(s, 12.0, txt_top + 0.02, 0.7, 0.34, f"{num:02d}", size=13, color=RGBColor(0xC5, 0xBE, 0xB6),
           bold=True, align=PP_ALIGN.RIGHT, font=FONT_EN)
    # 页脚
    tb(s, 0.78, 7.02, 8.0, 0.26, "EEG-to-Music 复现与边界分析 · 组会汇报", size=13, color=RGBColor(0xA8, 0xA2, 0x9E))
    tb(s, 11.0, 7.02, 1.55, 0.26, "2026.12", size=13, color=RGBColor(0xA8, 0xA2, 0x9E), align=PP_ALIGN.RIGHT)


def section(s, num, title, sub, accent=AMBER):
    """章节过渡页（调用前需 slide(bg_color=DARK)）"""
    tb(s, 1.0, 2.3, 2.0, 0.6, f"PART {num}", size=15, color=RGBColor(0xB4, 0x53, 0x09), bold=True, font=FONT_EN)
    tb(s, 1.0, 2.75, 10.5, 1.0, title, size=42, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True, line_spacing=1.1)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.02), Inches(3.95), Inches(0.75), Pt(3.5))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent
    bar.line.fill.background(); bar.shadow.inherit = False
    tb(s, 1.0, 4.28, 10.6, 0.9, sub, size=15, color=RGBColor(0xA8, 0xA2, 0x9E), line_spacing=1.5)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text.strip()


def table(s, x, y, w, h, rows, col_w=None, head_fill=AMBER, head_color=WHITE,
          font_size=12.5, row_h=None, zebra=True, first_col_bold=False):
    nrow, ncol = len(rows), len(rows[0])
    shape = s.shapes.add_table(nrow, ncol, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Emu(int(Inches(w) * cw / total))
    if row_h:
        for i, rh in enumerate(row_h):
            tbl.rows[i].height = Inches(rh)
    # 去掉默认样式的花哨边框
    for r in range(nrow):
        for c in range(ncol):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = head_fill
            elif zebra:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else RGBColor(0xF7, 0xF5, 0xF1)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.size = Pt(font_size)
            run.font.bold = (r == 0) or (first_col_bold and c == 0)
            run.font.name = FONT
            run.font.color.rgb = head_color if r == 0 else INK2
    return tbl


# =====================================================================
# 01 · 封面
# =====================================================================
s = slide(bg_color=DARK)

# 右侧装饰：波形
import math
for i in range(64):
    x = 8.3 + i * 0.072
    amp = (0.55 + 0.45 * math.sin(i * 0.22)) * abs(math.sin(i * 0.85 + 0.4))
    hgt = 0.12 + amp * 1.5
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.05 - hgt / 2), Inches(0.028), Inches(hgt))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xB4, 0x53, 0x09)
    b.line.fill.background(); b.shadow.inherit = False

tb(s, 0.95, 2.02, 7.4, 0.34, "组会报告  ·  EEG-to-Music", size=13, color=RGBColor(0xFB, 0xBF, 0x24), bold=True)
tb(s, 0.95, 2.36, 9.2, 0.92,
   "把脑电波", size=46, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True, line_spacing=1.0)
tb(s, 0.95, 3.34, 9.2, 0.92,
   "翻译成音乐", size=46, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True, line_spacing=1.0)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.98), Inches(4.42), Inches(1.15), Pt(4))
bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0xFB, 0xBF, 0x24)
bar.line.fill.background(); bar.shadow.inherit = False
tb(s, 0.95, 4.70, 7.6, 0.9,
   "一次论文复现，和一个“为什么没追上”的回答", size=18, color=RGBColor(0xD6, 0xD3, 0xD1), line_spacing=1.5)
tb(s, 0.95, 6.25, 8.0, 0.34, "2026 年 12 月  ·  组会分享  ·  面向非本方向同学",
   size=13, color=RGBColor(0x78, 0x71, 0x6C))
notes(s, """
今天讲两件事：把一篇 EEG-to-Music 的论文完整复现一遍，以及复现之后发现的那个问题。

任务一句话说清楚：人听歌的时候头皮上有可测的电活动，我们的目标是从这段电信号出发，重建出对应的音乐。这不是波形还原，后面会解释为什么。在座各位对脑都不陌生，所以我不铺垫脑电是什么，直接从任务设定讲起。

真正让这件事有价值的，是它反过来回答了神经科学的一个问题：大脑在听音乐时到底编码了多少音乐信息。如果只靠脑电就能重建出可听辨的音乐，说明这些信息确实存在于脑电里。

时间分配：前半段讲复现，重点是第二步对齐，那是整个方法的核心；后半段讲“为什么 50 选 1 这一项没追上”，那是今天的主线。
""")

# =====================================================================
# 02 · 今天讲什么（路线图）
# =====================================================================
s = slide()
head(s, "AGENDA", "今天讲什么：三个问题，一条线索", num=2)

items = [
    ("01", "这是什么任务？", "脑电怎么变成一张“表格”，模型要怎么从表格里读出音乐", AMBER, AMBER_L),
    ("02", "模型怎么做到的？", "三步流水线：先学会读脑电 → 再对上音乐 → 最后画出来", TEAL, TEAL_L),
    ("03", "为什么有一项没追上？", "全场重点：指标拆开看，九条路逐条排除", ROSE, ROSE_L),
]
y = 1.72
for no, t, d, c, cl in items:
    rect(s, 0.78, y, 11.78, 1.28, fill=WHITE, line=LINE, lw=1.0, radius=0.10)
    rect(s, 0.78, y, 0.115, 1.28, fill=c)
    tb(s, 1.22, y + 0.24, 0.8, 0.4, no, size=20, color=c, bold=True, font=FONT_EN)
    tb(s, 2.05, y + 0.20, 4.4, 0.42, t, size=19, color=INK, bold=True)
    tb(s, 2.05, y + 0.68, 6.6, 0.42, d, size=13, color=MUTE)
    y += 1.46

rect(s, 0.78, 6.16, 11.78, 0.60, fill=PAPER, line=None, radius=0.08)
tb(s, 1.02, 6.30, 11.3, 0.34,
   "一句话预告：模型其实早就“认得出是哪首歌”了，卡住的是“是歌里的第几秒”。",
   size=13, color=INK2, bold=True)
notes(s, """
先给路线图。

第一块，任务定义：输入是 125 通道、125 Hz 的脑电，输出是一段音频，评测怎么做。

第二块，方法：三步流水线——自监督预训练、对比学习对齐、扩散模型生成。我会重点讲第二步，因为它决定了后面所有指标。

第三块是主体：四项指标里 50 选 1 落后 12 个百分点，我做了系统的归因，结论和最初的直觉相反。

一句话预告，也是今天的结论：模型早就能认出是哪首歌，卡住的是“这是歌里的第几秒”。
""")

# =====================================================================
# 03 · 章节一
# =====================================================================
s = slide(bg_color=DARK)
section(s, "01", "这是什么任务？", "先认识脑电，再认识这道题到底在考什么", accent=AMBER)
notes(s, """
第一部分，任务。

这部分我只花很少时间——大家都有脑电背景，我不讲 EEG 是什么，只讲清楚三件事：数据的张量形状、任务的输入输出、评测的四个指标。这三件事定下来，后面才有讨论的基础。
""")

# =====================================================================
# 04 · 脑电是什么
# =====================================================================
s = slide()
head(s, "从哪里开始  ·  脑电", "脑电：给大脑做一次“录音”", num=4, accent=AMBER)
picture(s, "01_eeg_cap.png", 0.55, 1.70, w=8.45)
# 右侧解释卡
cards = [
    ("125 个电极", "贴在头皮上，像 125 个麦克风\n同时监听大脑的不同位置"),
    ("每秒 125 次", "每个电极每秒钟记 125 个数字\n（这个频率叫 125Hz）"),
    ("所以是“表格”", "1 秒脑电 = 125 行 × 125 列\n不是一条曲线，是一张数字表格"),
]
y = 1.72
for t, d in cards:
    tb(s, 9.28, y, 3.4, 0.34, t, size=15.5, color=AMBER, bold=True)
    tb(s, 9.28, y + 0.40, 3.45, 0.80, d, size=13, color=INK2, line_spacing=1.45)
    y += 1.42

rect(s, 0.78, 6.30, 11.78, 0.55, fill=AMBER_L, line=None, radius=0.08)
tb(s, 1.02, 6.42, 11.3, 0.3,
   "类比：不是给大脑拍视频，而是同时收到 125 个“收音机频道”的信号，再拼成一张表。",
   size=13, color=AMBER, bold=True)
notes(s, """
先把数据的形状说清楚，这是后面所有讨论的规格。

NMED 的采集是 125 个电极、采样率 125 Hz。取 1 秒窗口，就得到一个 125×125 的矩阵，一共 15600 个采样点。所以“一段脑电”在我们的管线里始终是一张二维表：纵轴是电极，横轴是时间。注意它不是传统意义上的多通道时间序列图，而是每个电极各自独立成行。

这一点很关键，因为论文的核心设计——第一层卷积只在时间方向滑动、不跨电极——就是冲着这个形状来的。我在预训练那页会展开。

右图的时频热力图是同一段信号，颜色表示功率。我不细讲，只是让大家对上号：后面提到“1 秒脑电”，指的就是这张 125×125 的表。
""")

# =====================================================================
# 05 · 任务定义
# =====================================================================
s = slide()
head(s, "从哪里开始  ·  任务", "任务：只看脑电，把音乐“猜”回来", num=5, accent=AMBER)
picture(s, "02_task.png", 0.45, 1.78, w=8.85)

tb(s, 9.35, 1.80, 3.4, 0.34, "为什么这件事值得做", size=14, color=TEAL, bold=True)
tb(s, 9.35, 2.20, 3.45, 2.6,
   "如果只凭脑电就能把音乐还原出来，说明大脑里确实“存着”这些信息。\n\n这是一个反向验证：知道了大脑编码了什么，才有可能进一步谈解码。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 0.78, 5.62, 11.78, 1.22, fill=PAPER, line=None, radius=0.10)
tb(s, 1.05, 5.76, 11.2, 0.32, "数据从哪来", size=13, color=AMBER, bold=True)
tb(s, 1.05, 6.08, 11.3, 0.66,
   "公开数据集 NMED：让人戴电极听完整首歌，同步记录脑电和音乐。T 子集 10 首歌 / 20 人，H 子集 4 首歌 / 48 人。\n训练集和测试集按 95 : 5 随机划分，随机种子固定，保证可复现。",
   size=13, color=INK2, line_spacing=1.5)
notes(s, """
任务的形式化定义。

输入：一段 1 秒的脑电，形状 125×125。输出：一段约 2.5 秒的音频。中间是我们训练的模型。

这里要先澄清一个常见误解：这不是“解码原曲”。原曲的信息量远大于脑电，一比一还原不可能。目标定位是“重建可听辨的语义内容”——节奏、曲风、情绪对得上，就是有意义的结果。后面讲指标时，“波形误差”这一类根本不出现，原因就在这里。

数据用公开的 NMED：T 子集 10 首歌、20 名被试；H 子集 4 首歌、48 名被试。训练/测试按 95:5 划分，随机种子固定。

补充一句给做脑电的同学：单试次、跨被试、1 秒窗口，这三个条件叠在一起是相当苛刻的设定，很多脑电解码工作会放宽其中至少一个。这一点在后面解释“为什么没追上”时还会回到。
""")

# =====================================================================
# 06 · 章节二
# =====================================================================
s = slide(bg_color=DARK)
section(s, "02", "模型怎么做到的", "三步：读懂脑电 → 对上音乐 → 画出声音", accent=TEAL)
notes(s, """
第二部分，方法。

整体是三步流水线：自监督预训练、对比学习对齐、扩散模型生成。三步各自解决一个问题，而且都能复用成熟组件。

我会把第二步对齐讲细一点，因为它是方法的核心，也是后面所有指标争议的来源。第一步和第三步只讲到“为什么这么设计”为止。
""")

# =====================================================================
# 07 · 三阶段总览
# =====================================================================
s = slide()
head(s, "方法  ·  全貌", "三步走：先学语言，再做翻译，最后开口说", num=7, accent=TEAL)
picture(s, "03_pipeline.png", 0.48, 1.68, w=8.75)

tb(s, 9.35, 1.72, 3.45, 0.34, "为什么要拆成三步", size=14, color=TEAL, bold=True)
tb(s, 9.35, 2.12, 3.45, 2.9,
   "脑电信噪比低、数据又少。\n\n一步到位训练一个“脑电直接到音乐”的大模型，数据根本不够。\n\n拆成三步，每步只解决一个明确的小问题，还能复用成熟方法。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 0.78, 6.12, 11.78, 0.72, fill=TEAL_L, line=None, radius=0.08)
tb(s, 1.02, 6.22, 11.3, 0.5,
   "三个阶段吃的“训练信号”不一样：① 完全不用标签；② 靠成对关系；③ 靠回归拟合。—— 这个差别后面会用到。",
   size=13, color=TEAL, bold=True, line_spacing=1.4)
notes(s, """
三步的分工，以及每一步吃的是哪种监督信号。

① 预训练：只用脑电，不用音乐标签，自监督。目的是让编码器先学会“读”这个信号，输出一个稳健的表征。
② 对齐：用成对的脑电—音乐，做对比学习。目的是把两个模态拉到同一个语义空间。
③ 生成：在已经对齐的表征上学一个条件映射，交给扩散模型生成音频。

为什么必须拆三步：脑电信噪比低、样本量小（T 子集只有 20 名被试）。端到端训练一个“脑电直接到音频”的大模型，数据量根本不够，模型会直接过拟合。拆开之后每一步只解决一个明确的小问题，而且可以借用各自领域已经成熟的组件——预训练借用 BYOL/DINO 那一套，音频侧借用 Whisper 或 CLAP，生成借用 AudioLDM。

底下这行字是后面的伏笔：三步的监督信号类型完全不同，所以三步的失败模式也不同。这一点在归因时会用到。
""")

# =====================================================================
# 08 · 预训练
# =====================================================================
s = slide()
head(s, "方法  ·  第一步", "预训练：学生做题，老师给参考答案", num=8, accent=AMBER)
picture(s, "04_teacher_student.png", 0.55, 1.74, w=8.60)

tb(s, 9.42, 1.72, 3.4, 0.34, "为什么需要这一步", size=14, color=AMBER, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.5,
   "脑电噪声很大，直接学“脑电配音乐”太难，模型学不动。先让它单纯地看大量脑电，学会提特征。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 9.30, 3.72, 3.5, 1.60, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.50, 3.84, 3.15, 0.3, "关键词：表征坍缩", size=13, color=ROSE, bold=True)
tb(s, 9.50, 4.14, 3.15, 1.04,
   "如果老师和学生都能随便改，两边会“合谋”：输出什么都一样，看着学会了，其实什么也没学到。",
   size=13, color=INK2, line_spacing=1.45)

rect(s, 9.30, 5.18, 3.5, 1.05, fill=PAPER, line=None, radius=0.08)
tb(s, 9.50, 5.28, 3.15, 0.3, "本项目的实测", size=13, color=AMBER, bold=True)
tb(s, 9.50, 5.58, 3.15, 0.55,
   "预训练损失 6.37 → 0.13，学生把老师学得很透。",
   size=13, color=INK2, line_spacing=1.45)

rect(s, 0.78, 6.45, 11.9, 0.42, fill=None, line=None)
tb(s, 0.78, 6.45, 11.9, 0.34,
   "论文的看家设计：卷积只在时间方向滑动，不跨电极 —— 让 125 个电极各自独立编码，直到后面的注意力层才“开会交流”。",
   size=13, color=MUTE)
notes(s, """
第一步，预训练。这一页只讲一个设计决策：为什么老师网络不参与梯度更新。

做法是自蒸馏。同一段脑电切两种视角：老师看 2 个全局视角，只丢 10% 的电极；学生看 8 个局部视角，丢 60% 的电极。学生的任务是预测老师的输出表示。

关键在于：只有学生走梯度，老师的参数是学生参数的指数滑动平均（EMA），动量从 0.996 逐渐升到 1.0。

为什么必须这样？如果两边都能自由更新，存在一个退化解：不管输入什么，两边都输出同一个常数向量。这时“预测得准”这个目标被完美满足，但表征完全坍缩，没有任何信息。这就是表征坍缩。用 EMA 固定老师，等于给学生一个“移动的靶子”，退化解被堵死。

另外还有两个配套的稳定化操作：输出做中心化，防止某一维数值独大；做锐化，防止分布过于平滑。三个合起来是防坍缩的三道锁。

这里还有一个和脑电特性直接相关的设计，也是论文标题里的贡献：第一层卷积只在时间方向滑动，不跨电极，让 125 个电极各自独立编码，直到后面的注意力层才做通道间混合，也就是“晚混合”。动机是单电极信噪比极低，如果第一层就把 125 个通道平均掉，微弱但具有判别性的信息会被直接淹没。

实测：损失从 6.37 降到 0.13。但要注意，损失小只说明学生拟合老师拟合得好，不等于表征有用——这个区分在讲指标时很重要。
""")

# =====================================================================
# 09 · 对齐
# =====================================================================
s = slide()
head(s, "方法  ·  第二步", "对齐：把脑电和音乐放进同一张“地图”", num=9, accent=TEAL)
picture(s, "05_matrix.png", 0.50, 1.52, w=8.72)

tb(s, 9.42, 1.72, 3.4, 0.34, "打个比方", size=14, color=TEAL, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.3,
   "小朋友玩闪卡：图片配单词。练熟了以后，只给图片，他也能从一堆卡片里挑出对应的词。",
   size=13, color=INK2, line_spacing=1.6)

tb(s, 9.42, 3.55, 3.4, 0.34, "本质是选择题", size=14, color=TEAL, bold=True)
tb(s, 9.42, 3.95, 3.4, 1.05,
   "batch 有 50 条，就是“50 选 1”。\n干扰项越多，题目越难，模型学到的区分越细。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 9.30, 5.20, 3.5, 1.10, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.50, 5.30, 3.15, 0.3, "埋一个伏笔", size=13, color=AMBER, bold=True)
tb(s, 9.50, 5.60, 3.15, 0.6,
   "后面我会怀疑“batch 太小”，就是从这句“干扰项越多题目越难”来的。",
   size=13, color=INK2, line_spacing=1.45)
notes(s, """
第二步，对齐。这是整个方法的核心，也是我今天讲得最细的一页。

设定是这样的：一个 batch 里取 N 对样本。脑电经过编码器得到 z_e，音乐经过一个冻结的音频编码器得到 z_m，两侧都做 L2 归一化，然后算 N×N 的余弦相似度矩阵。训练目标是 InfoNCE：对每一行做 softmax，让对角线（正确配对）的概率最大。温度由可学习的 logit_scale 控制，初始化在 log(1/0.07) 附近，也就是温度约 0.07。

这里有三个点值得停一下。

第一，batch 大小直接就是负样本数量。N=50 意味着每行有 49 个干扰项，随机猜的中奖率是 2%；N=500 时是 0.2%。这是我们后面怀疑“batch 太小”的直接来源——原文用 500，我们受显存限制只能用 128。

第二，音乐侧的编码器是冻结的。它不参与训练，只提供一个固定的参照系。这一点很重要：如果它也在动，两个模态可以“合谋”把相似度整体抬高，训练目标就失去意义了。冻结之后，脑电侧必须真的向音乐空间的几何结构靠拢。

第三，这个目标只约束“哪一对是配对的”，不约束“这一对内部的时间细节”。也就是说，InfoNCE 是一个歌级/片段级的判别目标，它对应到指标上的就是 top-1 检索准确率。理解这一点，就能预判后面会发生什么：如果同一首歌内部的不同时刻在音乐空间里本来就靠得很近，那么 InfoNCE 并不会去把它们分开，因为分开它们对损失没有帮助。这正是我们后来观察到的现象。

右边两张卡是给不熟悉对比学习的同学的类比：闪卡配对，以及“几选一”的选择题。看过就够，不展开。
""")

# =====================================================================
# 10 · 生成
# =====================================================================
s = slide()
head(s, "方法  ·  第三步", "生成：从一团噪声里“显影”出音乐", num=10, accent=PURPLE)
picture(s, "06_diffusion.png", 0.52, 2.02, w=8.80)

tb(s, 9.42, 1.72, 3.4, 0.34, "怎么把脑电接进来", size=14, color=PURPLE, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.35,
   "用一个最简单的线性映射（岭回归），把脑电指纹翻译成生成器能读懂的条件向量。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 9.30, 3.62, 3.5, 1.45, fill=PURPLE_L, line=None, radius=0.08)
tb(s, 9.50, 3.72, 3.15, 0.3, "为什么用最“土”的岭回归", size=13, color=PURPLE, bold=True)
tb(s, 9.50, 4.02, 3.15, 0.95,
   "数据少，复杂模型容易过拟合；对齐阶段已经把硬活干完，最后一步只需要一个稳定的线性微调。",
   size=13, color=INK2, line_spacing=1.45)

rect(s, 9.30, 5.18, 3.5, 1.40, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.50, 5.32, 3.15, 0.3, "必须澄清的误解", size=13, color=ROSE, bold=True)
tb(s, 9.50, 5.52, 3.15, 0.95,
   "这不是把原曲解码出来，而是照着条件重新画一遍。同一段脑电跑两次，结果都不一样。",
   size=13, color=INK2, line_spacing=1.45)
notes(s, """
第三步，生成。这一页讲清楚两件事：条件是怎么接进来的，以及为什么这里用最简单的模型。

前两步做完，模型只具备检索能力。要生成新音频，需要一个从脑电表征到“音频生成条件”的映射。这里用岭回归——一个线性映射——把脑电向量投影到 AudioLDM 的条件空间，然后 AudioLDM 从这个条件出发，从高斯噪声开始逐步去噪，生成 2.5 秒音频。

为什么用线性模型而不是再训一个网络？两个原因。一是样本量小，任何非线性映射都容易过拟合；二是对齐阶段已经把最难的部分做完了，脑电表征和音乐语义空间已经对齐，最后一步本质上只是换一个坐标系，线性变换足够。这一步如果做复杂了，反而会把对齐好的结构破坏掉。

这里必须澄清一个误解：这不是“解码原曲”。两个证据。第一，同一段脑电跑两次结果不同，因为初始噪声随机；如果真是解码，两次应该一致。第二，输入 15600 维压缩到 512 维，压缩了三十倍，波形级细节在这一步就已经不可逆地丢失了。

所以任务的目标从一开始就是语义级重建。这也解释了为什么原文的全部指标都是语义/检索类指标，没有一项是波形误差。
""")

# =====================================================================
# 11 · 评测指标
# =====================================================================
s = slide()
head(s, "怎么算“做得好”", "四项指标：两个考“像不像”，两个考“找不找得到”", num=11, accent=AMBER, tsize=27)
picture(s, "07_metrics.png", 0.42, 1.62, w=9.10)

tb(s, 9.78, 1.72, 3.1, 0.34, "两类指标", size=13.5, color=AMBER, bold=True)
rows = [
    ("生成像不像", "CLAP 分数、曲风分类\n看生成音频的语义/风格", PURPLE),
    ("检索认不认得出", "50 选 1、14 选 1\n看脑电能否找出对应音乐", TEAL),
]
y = 2.14
for t, d, c in rows:
    rect(s, 9.42, y, 3.35, 1.40, fill=WHITE, line=c, lw=1.0, radius=0.08)
    tb(s, 9.60, y + 0.10, 3.0, 0.30, t, size=13, color=c, bold=True)
    tb(s, 9.60, y + 0.44, 3.0, 0.88, d, size=12.5, color=INK2, line_spacing=1.35)
    y += 1.46

rect(s, 9.42, 5.02, 3.35, 1.42, fill=PAPER, line=None, radius=0.08)
tb(s, 9.60, 5.12, 3.0, 0.30, "为什么要“50 选 1”这种考法", size=13, color=AMBER, bold=True)
tb(s, 9.60, 5.46, 3.0, 0.92,
   "直接比波形没意义（生成本就不追求波形一致），用检索能公平地考“语义对不对得上”。",
   size=13, color=INK2, line_spacing=1.45)
notes(s, """
四项指标，两组，各自考的东西不同。

左边两个考“生成像不像”：CLAP 分数衡量生成音频与参考音频在 CLAP 空间里的语义相似度；曲风分类是 10 选 1，看生成音频的曲风标签对不对。

右边两个考“检索认不认得出”：把一段脑电和 50（或 14）段音乐混在一起，看模型能不能挑出正确的那一段。

给做脑电的同学一个参照系：CLAP 是两个音频嵌入之间的相似度，量纲上没有绝对意义，只有相对比较有意义；随机基线是 0，所以 0.686 这个数本身不能直接解读成“68.6% 正确”。

检索类指标才有明确的随机基线：50 选 1 是 2%，14 选 1 是 7.1%，10 选 1 曲风是 10%。这也是为什么后面归因时我主要盯着 50 选 1——它是唯一一个“精确到秒”的指标，随机基线又最低，判别力最强。

还有一点要提前说：为什么不用波形误差（比如 MSE）？因为生成模型的输出本身带随机性，同一条输入两次结果不同，波形误差在这样的设定下没有意义。用检索来考“语义对不对得上”，是这个任务的合理选择。
""")

# =====================================================================
# 12 · 复现成绩
# =====================================================================
s = slide()
head(s, "复现", "四项里三项达标或超越，只有“精确到秒”那项落后", num=12, accent=AMBER)
table(s, 0.78, 1.72, 7.55, 2.85, [
    ["指标", "本项目", "原论文", "判定"],
    ["CLAP 分数（听感像不像）", "0.686", "0.683", "达标"],
    ["14 选 1 识别（认歌）", "86.2%", "69.2%", "超越"],
    ["10 选 1 曲风", "20.0%", "20.3%", "持平"],
    ["50 选 1 识别（精确到秒）", "36.5%", "48.7%", "落后 12.2 pp"],
], col_w=[3.0, 1.25, 1.25, 1.5], font_size=12.2, row_h=[0.5, 0.55, 0.55, 0.55, 0.55])

rect(s, 0.78, 4.66, 7.55, 1.62, fill=AMBER_L, line=None, radius=0.08)
tb(s, 1.02, 4.84, 7.1, 0.3, "唯一的一处妥协，主动交代", size=13, color=AMBER, bold=True)
tb(s, 1.02, 5.10, 7.1, 1.06,
   "原文对齐阶段 batch 用 500，本机 RTX 3090 只有 24G 显存，跑 500 直接爆显存，只能降到 128。\n这是整个复现里唯一的妥协，也是我后来所有排查的起点。",
   size=13, color=INK2, line_spacing=1.5)

tb(s, 8.62, 1.75, 4.3, 0.34, "当时的推理（很自然，但后来被推翻了）", size=13, color=ROSE, bold=True)
tb(s, 8.62, 2.15, 4.2, 1.4,
   "“对比学习靠干扰项学区分。原文 500 个干扰项，我只有 128 个，所以学得不够细。”",
   size=13, color=INK2, line_spacing=1.6, italic=True)
arw = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(9.35), Inches(3.48), Inches(0.30), Inches(0.36))
arw.fill.solid(); arw.fill.fore_color.rgb = RGBColor(0xD6, 0xD3, 0xD1)
arw.line.fill.background(); arw.shadow.inherit = False
tb(s, 8.62, 4.02, 4.2, 0.34, "于是接下来的问题是：", size=13, color=MUTE, bold=True)
tb(s, 8.62, 4.40, 4.2, 1.6,
   "到底是训练配置不够，还是这一项本身就更难？\n\n这两件事必须分清楚，否则调参调到最后，也不知道自己在调什么。",
   size=13, color=INK2, line_spacing=1.6)
notes(s, """
成绩单，以及当时的第一反应。

配置：预训练 40k 步、batch 64；对齐 30k 步、batch 128。原文对齐阶段用 batch 500，我们的 3090 只有 24G 显存，500 直接爆显存，降到 128。这是整个复现里唯一一处配置妥协，我主动标出来。

结果：CLAP 0.686 对 0.683，一致；14 选 1 是 86.2 对 69.2，明显超过；曲风 20.0 对 20.3，持平；50 选 1 是 36.5 对 48.7，落后 12.2 个百分点。

这个分布很有意思：所有“宽松”的指标都达标或超越，唯一落后的那一项，恰好是唯一要求精确到秒的。

当时的推理很自然，也符合对比学习的常识：InfoNCE 的负样本数就是 batch 大小，我们 128、原文 500，负样本少 4 倍，学到的区分自然更粗。所以第一反应是——把 batch 撑大。

在动手之前我先做了一件事：把 50 选 1 这个指标拆开看。下一页就是转折点。
""")

# =====================================================================
# 13 · 章节三
# =====================================================================
s = slide(bg_color=DARK)
section(s, "03", "为什么没追上", "把“50 选 1”拆开，答案和直觉完全相反", accent=ROSE)
notes(s, """
第三部分，主体。

我先给结论：最初“batch 太小”的判断是错的。真正的瓶颈在信号，不在训练配置。

接下来按这个顺序讲：先做指标拆解，定位问题性质；再用三条证据排除 batch；然后用一组控制变量实验逐一排除其余八个方向；最后给出我现在的解释和它的边界。
""")

# =====================================================================
# 14 · 指标解耦
# =====================================================================
s = slide()
head(s, "转折点", "把“50 选 1”拆成两题，差距一下就出来了", num=14, accent=ROSE)
picture(s, "08_decouple.png", 0.55, 1.66, w=8.80)

tb(s, 9.5, 1.70, 3.3, 0.34, "这说明什么", size=13.5, color=ROSE, bold=True)
tb(s, 9.5, 2.10, 3.32, 2.2,
   "模型早就能认出“是哪首歌”了。\n\n真正卡住的是：这是歌里的第几秒。\n\n问题的性质一下子就变了 —— 不再是“模型能力不够”，而是“信号里到底有没有这个信息”。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 9.38, 4.34, 3.5, 1.22, fill=TEAL_L, line=None, radius=0.08)
tb(s, 9.56, 4.44, 3.15, 0.28, "排序上看也很一致", size=13, color=TEAL, bold=True)
tb(s, 9.56, 4.76, 3.15, 0.72,
   "top-5 命中 91.3%、top-10 命中 97.4%：几乎总在前几名，只是不一定是第一。",
   size=13, color=INK2, line_spacing=1.4)

rect(s, 9.38, 5.62, 3.5, 1.20, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.56, 5.70, 3.15, 0.28, "还有个更直接的数字", size=13, color=ROSE, bold=True)
tb(s, 9.56, 6.00, 3.15, 0.76,
   "63.6% 的样本里，正确配对反而比同歌的其他片段更不像。",
   size=13, color=INK2, line_spacing=1.4)
notes(s, """
这一页是整个报告的转折点，做法很简单：把同一个指标用两种口径各算一遍。

pair-acc：严格口径，必须命中同一首歌、同一秒，36.2%。
song-acc：放宽到歌级，只要命中同一首歌，94.5%。

两者差 58 个百分点。这个差距本身就是信息：模型完全具备跨歌判别能力，失败发生在歌内部的时间定位上。

再看排序信息：top-5 命中 91.3%，top-10 命中 97.4%。也就是说正确答案几乎总在前几名，只是不一定排第一。这说明表征空间没有乱，只是在“同一首歌内部的多个时刻”之间缺乏分辨力。

最直接的证据是相似度分布：63.6% 的样本里，正确配对的相似度反而低于同歌的另一个片段。

到这里问题的性质变了。原来是“模型能力够不够”，现在是“1 秒脑电里到底有没有可用于区分时刻的信息”。这两个问题的处理方式完全不同：前者靠调模型，后者要靠换信号或换窗口。
""")

# =====================================================================
# 15 · 类比页
# =====================================================================
s = slide()
head(s, "换一种说法", "认得出是谁，认不出是哪一张", num=15, accent=ROSE)
picture(s, "11_analogy.png", 0.42, 1.98, w=9.05)

tb(s, 9.75, 1.75, 3.1, 0.34, "为什么“认第几秒”这么难", size=13, color=ROSE, bold=True)
tb(s, 9.75, 2.15, 3.12, 2.0,
   "“是哪首歌”考的是风格、节奏、音色 —— 1 秒里信息充足。\n\n“是第几秒”考的是细粒度的时间锚定 —— 1 秒脑电里这点信息本就稀薄。",
   size=13, color=INK2, line_spacing=1.6)

rect(s, 9.65, 4.12, 3.4, 1.38, fill=PAPER, line=None, radius=0.08)
tb(s, 9.83, 4.22, 3.05, 0.28, "分布上的表现", size=13, color=AMBER, bold=True)
tb(s, 9.83, 4.54, 3.05, 0.90,
   "同一首歌相邻 1 秒的片段，在模型眼里相似度极高，盖过了正确配对。",
   size=13, color=INK2, line_spacing=1.45)

rect(s, 9.65, 5.58, 3.4, 1.26, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.83, 5.66, 3.05, 0.28, "所以真正的问法是", size=13, color=ROSE, bold=True)
tb(s, 9.83, 5.98, 3.05, 0.80,
   "不是“怎么把模型调强”，而是“1 秒脑电里到底有没有这个信息”。",
   size=13, color=INK2, line_spacing=1.45)
notes(s, """
用一个日常的例子把这个区分固定下来，这页很快。

认人：看到正脸，一眼认出是张三。对应 song-acc，94.5%。
认照片：要求认出这是张三上周二 15:07 拍的那张侧脸。对应 pair-acc，36.2%。

认人靠的是“气质”——整体风格、音色、节奏；这些在 1 秒脑电里信息充足。认到具体某一张靠的是“编号”——细粒度的时间锚定；1 秒脑电里这部分信息本来就稀薄。

所以真正该问的问题不是“怎么把模型调强”，而是“这个窗口里到底有没有这个信息”。这个问题决定了后面所有实验的设计思路：如果是信息本身不在，那么任何在模型侧的努力都不会有效。这正是我们接下来要验证的。
""")

# =====================================================================
# 16 · 诊断：三条反向证据
# =====================================================================
s = slide()
head(s, "诊断", "三条证据同时指向：不是 batch 的问题", num=16, accent=ROSE)

ev = [
    ("证据一", "跨歌区分早就够了", "如果真是负样本不足导致区分力弱，模型不可能认出是哪首歌。但它有 94.5%。", TEAL),
    ("证据二", "硬把 batch 撑到 500，反而崩了", "用 GradCache 技术绕过显存，真正模拟出 batch 500。结果 36.2% → 16.3%。", ROSE),
    ("证据三", "扩大负样本，同样反降", "又试了记忆库（memory bank），把历史样本存起来当额外干扰项。36.2% → 28.9%。", ROSE),
]
x = 0.78
for tag, t, d, c in ev:
    rect(s, x, 1.72, 3.82, 2.45, fill=WHITE, line=c, lw=1.2, radius=0.10)
    tb(s, x + 0.28, 1.90, 3.2, 0.30, tag, size=12, color=c, bold=True)
    tb(s, x + 0.28, 2.22, 3.3, 0.75, t, size=14.5, color=INK, bold=True, line_spacing=1.3)
    tb(s, x + 0.28, 3.00, 3.3, 1.02, d, size=12.5, color=INK2, line_spacing=1.55)
    x += 4.0

rect(s, 0.78, 4.42, 11.78, 1.32, fill=PAPER, line=None, radius=0.10)
tb(s, 1.05, 4.54, 2.6, 0.3, "GradCache 那次实验的细节", size=13, color=AMBER, bold=True)
tb(s, 1.05, 4.86, 11.3, 0.78,
   "训练集准确率 99%，测试集 16%，两者差 0.83 —— 这是典型的过拟合：模型把训练集背下来了，一到新数据就崩。\n所以 batch 更大反而更差，不是因为容量不够，而是因为模型记东西记过头了。连“认歌”都从 94.5% 掉到 55%。",
   size=13, color=INK2, line_spacing=1.5)

tb(s, 0.78, 6.06, 11.8, 0.6, "→ 负样本量这个方向，可以排除。", size=17, color=ROSE, bold=True)
notes(s, """
第一个要排除的怀疑：batch 太小。三条独立证据。

证据一，反证。如果负样本不足导致跨类区分力弱，模型不可能认出是哪首歌。但 song-acc 是 94.5%。跨歌区分早就不是瓶颈，所以说“区分力不够”站不住。

证据二，直接做实验。用 GradCache 做梯度缓存，在 24G 显存上真实模拟 batch 500，也就是原文配置。如果假设成立，指标应该往 48.7 靠。结果掉到 16.3%。

证据三，换一条路扩大负样本：memory bank，把历史样本的嵌入存下来当额外干扰项。结果 28.9%。

证据二那组要看训练/测试差距：训练集 99%、测试集 16%，差 0.83。这是典型过拟合，模型把训练集背下来了。所以 batch 更大反而更差，不是容量不够，是模型记住了训练样本。连 song-acc 都从 94.5 掉到 55。这说明“把 batch 撑大”这条路本身在 20 名被试的样本量下就不可行。

负样本量这个方向，排除。
""")

# =====================================================================
# 17 · sim-gap 分布
# =====================================================================
s = slide()
head(s, "诊断", "换个角度看：正确配对常常输给“同歌的邻居”", num=17, accent=ROSE)
picture(s, "09_simgap.png", 0.30, 2.18, w=9.35)

tb(s, 9.85, 1.72, 3.05, 0.34, "怎么读这张图", size=13, color=ROSE, bold=True)
tb(s, 9.85, 2.12, 3.02, 2.3,
   "横轴 = 正确配对的相似度 减去 最强“同歌干扰”的相似度。\n\n竖线右边代表“正确配对赢了”，左边代表“输给了同歌的邻居”。\n\n六成以上的样本落在左边。",
   size=13, color=INK2, line_spacing=1.55)

rect(s, 9.75, 4.42, 3.15, 1.52, fill=PAPER, line=None, radius=0.08)
tb(s, 9.92, 4.52, 2.85, 0.28, "这不是“差一点”", size=13, color=AMBER, bold=True)
tb(s, 9.92, 4.86, 2.85, 0.98,
   "正确答案排第 2、第 3 很常见；关键是第一名经常是同歌的另一个片段。",
   size=13, color=INK2, line_spacing=1.45)

tb(s, 9.85, 5.98, 3.05, 0.55,
   "→ 模型学的不是“秒”，而是“歌”。", size=13, color=ROSE, bold=True)
notes(s, """
换一个角度，从相似度的分布看同一个结论。

横轴是 sim-gap：正确配对的相似度，减去最强“同歌干扰”的相似度。正值表示正确配对赢，负值表示输给了同歌的邻居。红线是 0。

63.6% 的样本落在负侧。这不是“差一点”：正确答案常常排第 2、第 3，而第一名往往是同一首歌的另一个片段。

从表征学习的角度看，这说明对齐后的空间里，“歌”这个维度的方差远大于“歌内时刻”这个维度。InfoNCE 只要求对角线在行内最大，它没有任何动力去把同一首歌内部的时刻推开——因为推开它们对损失没有贡献。这是损失函数的性质，不是训练不充分。

顺便说一句：这个现象在音乐检索里其实很常见，同一首歌的相邻片段在音频空间里本来就高度相似。脑电这边只是把这个问题放大了。
""")

# =====================================================================
# 18 · 消融设计
# =====================================================================
s = slide()
head(s, "排查", "排除了 batch，还剩哪些嫌疑人？", num=18, accent=AMBER)

tb(s, 0.78, 1.66, 7.3, 0.4, "方法是控制变量：每次只改一个东西，其他全部冻结", size=14, color=INK, bold=True)
tb(s, 0.78, 2.12, 7.3, 0.9,
   "就像修车：怀疑轮胎、发动机、油品，一次只换一个，才能知道到底是谁的问题。每组训练都跑同样的数据、同样的评估脚本。",
   size=13, color=INK2, line_spacing=1.55)

table(s, 0.78, 3.14, 7.35, 2.55, [
    ["消融点", "改什么", "想验证的猜想"],
    ["聚合方式", "求平均 → 取最大", "是不是求平均把信息压没了"],
    ["窗口长度", "1 秒 → 2 秒", "是不是上下文不够"],
    ["切片大小", "patch 50 → 25", "是不是时间分辨率太粗"],
], col_w=[1.35, 2.0, 3.3], font_size=12, row_h=[0.52, 0.62, 0.62, 0.62])

tb(s, 0.78, 6.02, 7.35, 0.55,
   "判定标准：提升超过 3 个百分点才算有效，低于算持平。这一步不是为了找更好的配置，而是逐一排除可能性。",
   size=13, color=MUTE, line_spacing=1.45)

bx, by = 8.52, 1.66
rect(s, bx, by, 4.05, 2.28, fill=PAPER, line=None, radius=0.10)
tb(s, bx + 0.26, by + 0.14, 3.55, 0.34, "patch25：设计得最干净的一组", size=13, color=AMBER, bold=True)
tb(s, bx + 0.26, by + 0.54, 3.55, 1.62,
   "把时间碎片从 2 个增加到 5 个，可用样本数保持不变（66131 条）。\n\n这样就把“时间分辨率”和“数据量”彻底分开了。",
   size=12.5, color=INK2, line_spacing=1.45)

rect(s, bx, by + 2.48, 4.05, 1.75, fill=ROSE_L, line=None, radius=0.10)
tb(s, bx + 0.26, by + 2.60, 3.55, 0.34, "为什么不能直接拉长窗口", size=13, color=ROSE, bold=True)
tb(s, bx + 0.26, by + 2.98, 3.55, 1.14,
   "窗口拉长，时间信息多了，但可用样本数会减半。两个因素混在一起，就说不清是谁的功劳。",
   size=12.5, color=INK2, line_spacing=1.45)
notes(s, """
batch 排除之后，还剩八个可调环节。这一页讲排查方法，不逐条讲结果。

方法是控制变量：每次只改一个，其余全部冻结，用同一套数据和同一个评估脚本。判定标准事先定好：提升超过 3 个百分点才算有效，否则算持平。这样避免事后挑对自己有利的解释。

三个主要消融点：聚合方式（求平均换成取最大）、窗口长度（1 秒到 2 秒）、切片粒度（patch 50 到 25）。分别对应“信息被聚合压掉了”、“上下文不够”、“时间分辨率太粗”三个猜想。

这里要专门说 patch25 这组，因为它设计得最干净。直接把窗口拉到 2 秒有个混淆：时间信息变多，但可用样本数减半，两个因素混在一起，说不清是谁的作用。patch25 的做法是把时间碎片从 2 个增加到 5 个，而可用样本数保持不变（66131 条），这样就只动了时间分辨率这一个变量。

这一步的目的不是找更好的配置，而是逐一排除。所以预期结果大多是负的，负结果本身也是信息。
""")

# =====================================================================
# 19 · 消融结果
# =====================================================================
s = slide()
head(s, "排查", "三组改完全部下降，基线反而最高", num=19, accent=ROSE)
picture(s, "12_ablation.png", 0.45, 1.96, w=8.95)

tb(s, 9.55, 1.72, 3.3, 0.34, "关键看最后那列", size=13, color=ROSE, bold=True)
tb(s, 9.55, 2.12, 3.32, 1.5,
   "训练集和测试集的差都小于 0.06 —— 说明不是训练不够，也不是过拟合，就是单纯地变差了。",
   size=13, color=INK2, line_spacing=1.55)

rect(s, 9.43, 3.72, 3.5, 1.55, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.61, 3.83, 3.15, 0.28, "patch25 的结论", size=13, color=AMBER, bold=True)
tb(s, 9.61, 4.13, 3.15, 1.05,
   "在样本量完全不变的前提下，只是把时间切得更细，指标依然下降。\n→ 时间分辨率不是瓶颈。",
   size=13, color=INK2, line_spacing=1.45)

rect(s, 9.43, 5.36, 3.5, 1.32, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.61, 5.46, 3.15, 0.28, "统一解释", size=13, color=ROSE, bold=True)
tb(s, 9.61, 5.74, 3.15, 0.86,
   "为什么这些“改进”全都无效：它们都作用在可调环节，没有一条能补上“片段级时间锚定”需要的信息。",
   size=13, color=INK2, line_spacing=1.4)
notes(s, """
三组结果全部低于基线，基线 36.2%。

取最大 29.7%，窗口两秒 26.6%，patch25 31.4%。

关键看训练/测试差：分别是 0.02、0.04、0.02，都很小。这说明三组都不是“训练不够”或“过拟合”，而是模型能力所及的上限就是降低了。换句话说，这些改动触碰到的不是瓶颈。

patch25 这组最重要：样本量完全不变，只是把时间切得更细，指标依然下降。所以“时间分辨率太粗”这个解释被排除了——切得更细并没有带来更多可用信息。

这引出一个统一解释：这些改进全都作用在“可调环节”，而没有一条能增加“片段级时间锚定”所需的信息。这也解释了为什么九次尝试全部无效——它们都在同一层面上做文章。
""")

# =====================================================================
# 20 · 排除清单
# =====================================================================
s = slide()
head(s, "排查", "把九个方向并排看：没有一条路走通", num=20, accent=ROSE)
picture(s, "10_exclusions.png", 0.28, 1.98, w=8.95)

tb(s, 9.6, 1.70, 3.25, 0.34, "合起来看覆盖面", size=13, color=ROSE, bold=True)
tb(s, 9.6, 2.10, 3.28, 2.0,
   "负样本量、损失函数形式、编码器结构、对齐目标、聚合方式、窗口长度、切片粒度、数据增强 —— 全部逐项排除。",
   size=13, color=INK2, line_spacing=1.55)

rect(s, 9.48, 4.26, 3.45, 1.62, fill=TEAL_L, line=None, radius=0.08)
tb(s, 9.66, 4.38, 3.1, 0.28, "数据侧也试过", size=13, color=TEAL, bold=True)
tb(s, 9.66, 4.72, 3.1, 1.06,
   "用 CVAE 合成脑电做数据增强。合成信号像脑电，但守不住与音乐的配对，等于稀释配对信息。",
   size=13, color=INK2, line_spacing=1.4)

tb(s, 9.6, 5.86, 3.28, 0.6,
   "→ 剩下的差异，只能归因到信号本身。", size=13, color=ROSE, bold=True)
notes(s, """
把九个方向放在一起，看覆盖面。

负样本量、记忆库、聚合方式、窗口长度、切片粒度、损失函数形式、对齐目标、编码器底座、数据增强。九条路，全部没有超过基线。

不逐条讲，只说两个值得注意的。一个是编码器底座换成 LaBraM——这是目前脑电领域比较强的预训练模型，直接换上应该有增益，结果崩到 3.6%。这说明问题不在编码器容量，换更强的底座反而破坏了已经对齐的结构。

另一个是数据增强，从数据侧下手：用 CVAE 以“音乐特征 + 被试编号”为条件合成脑电。合成信号确实像脑电（重建相关 0.79），但守不住配对关系——把音乐条件整体置零，重建质量几乎不变。也就是说，它学到的是“该被试脑电的通用形状”，不是“这段音乐对应的脑电”。合成样本混进训练集只会稀释配对信息。

九条路都排除之后，剩下的解释只有一个：差异不在可调环节，在信号本身。
""")

# =====================================================================
# 21 · 结论
# =====================================================================
s = slide()
head(s, "结论", "两条结论，一句自我定位", num=21, accent=TEAL)
picture(s, "13_ceiling.png", 0.50, 1.72, w=8.75)

tb(s, 9.6, 1.72, 3.25, 0.34, "结论一", size=13, color=TEAL, bold=True)
tb(s, 9.6, 2.10, 3.28, 1.4,
   "50 选 1 的上限，由“1 秒窗口内片段的可分辨性”决定，不由训练配置决定。",
   size=13, color=INK2, line_spacing=1.55, bold=True)

tb(s, 9.6, 3.42, 3.25, 0.34, "结论二", size=13, color=TEAL, bold=True)
tb(s, 9.6, 3.80, 3.28, 1.4,
   "song-acc 的 94.5%，才是这套系统在当前信号条件下真正能做到的水平。",
   size=13, color=INK2, line_spacing=1.55, bold=True)

rect(s, 9.48, 5.20, 3.45, 1.46, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.66, 5.38, 3.1, 0.28, "和原文差距怎么解释", size=13, color=AMBER, bold=True)
tb(s, 9.66, 5.58, 3.1, 1.00,
   "倾向于是评估设置不同 / 原文用了更长的上下文建模，不是单纯 batch 大小。这一条属于推测，没有完全证实。",
   size=13, color=INK2, line_spacing=1.4)
notes(s, """
两条结论。

结论一：50 选 1 的上限由“1 秒窗口内片段的可分辨性”决定，而不是由训练配置决定。这个说法有边界——它是对我们现在这个数据设定成立的，不是说这个任务整体不可做。

结论二：song-acc 94.5% 才是这套系统在当前信号条件下真实的能力水平。36.5% 不是“复现失败”，是 1 秒窗口的信息上界。

和原文的关系，我保持克制：原文 48.7，我们 36.5，差 12 个百分点。我倾向于两个原因——评估设置可能有差异（比如检索池的构造方式），以及原文可能用了更长的上下文建模。这一条我没有完全证实，属于推测，欢迎讨论。

需要说明的是，这个结论如果要证伪，方式很明确：找到一种在 1 秒窗口下能把 pair-acc 显著推过 48.7 的方法。我试了九条都没有，但这不等于不存在。
""")

# =====================================================================
# 22 · 局限与诚实交代
# =====================================================================
s = slide()
head(s, "边界", "主动交代：三个容易被问倒的地方", num=22, accent=AMBER)
picture(s, "14_not_original.png", 0.55, 2.22, w=8.75)

tb(s, 9.6, 1.72, 3.25, 0.34, "还有三条边界", size=13, color=AMBER, bold=True)
lim = [
    "结论只在 NMED 数据集、1 秒窗口下成立",
    "没有做跨被试泛化实验（换个人会怎样不清楚）",
    "没有主观听感评测，CLAP 只是近似",
]
y = 2.14
for t in lim:
    tb(s, 9.6, y, 0.22, 0.3, "·", size=14, color=AMBER, bold=True)
    tb(s, 9.86, y, 3.0, 0.66, t, size=12.5, color=INK2, line_spacing=1.5)
    y += 0.72

rect(s, 9.48, 4.42, 3.45, 2.0, fill=PAPER, line=None, radius=0.10)
tb(s, 9.66, 4.54, 3.1, 0.3, "为什么要把这些说清楚", size=13, color=INK2, bold=True)
tb(s, 9.66, 4.86, 3.1, 1.45,
   "复现的价值在于“诚实”：哪里一致、哪里妥协、哪里做不到，都要能指得出来。\n否则结论会被过度使用。",
   size=13, color=INK2, line_spacing=1.5)
notes(s, """
主动交代几个容易被问到的点。

第一，batch 128：原文 500，3090 的 24G 显存放不下。这是唯一一处妥协。不过后面用 GradCache 做过 batch 500 的对照，反而更差，所以这个妥协没有影响结论方向。

第二，音乐编码器：论文正文写 CLAP，代码默认是 Whisper。我按代码复现，另外补了 CLAP 的对照，两者持平。这一点必须说清楚，因为对着代码看会发现。

第三，生成的是不是原曲：不是。15600 维压到 512 维，同一输入两次结果都不同。任务是语义级重建。

三条边界：结论只在 NMED、1 秒窗口下成立；没有做跨被试泛化（换没见过的被试会怎样不清楚）；没有主观听感评测，CLAP 只是近似。

为什么专门列这些：复现的价值在于能把“哪里一致、哪里妥协、哪里做不到”都指出来。不标清楚，结论会被过度外推。
""")

# =====================================================================
# 23 · 后续方向
# =====================================================================
s = slide()
head(s, "下一步", "往哪走：四条路，按代价从低到高", num=23, accent=TEAL)
picture(s, "15_roadmap.png", 0.42, 2.42, w=9.20)

tb(s, 9.85, 1.72, 3.0, 0.34, "每条的代价", size=13, color=TEAL, bold=True)
plan = [
    ("现在", "已排除九条，结论可写", TEAL),
    ("近期", "补数据 + 跑满步数，约 1.5 天", AMBER),
    ("中期", "需要新方法设计，风险较高", PURPLE),
    ("远期", "重新定义任务，是取舍问题", ROSE),
]
y = 2.14
for t, d, c in plan:
    tb(s, 9.85, y, 0.75, 0.30, t, size=12, color=c, bold=True)
    tb(s, 10.6, y, 2.3, 0.58, d, size=12, color=INK2, line_spacing=1.4)
    y += 0.80

rect(s, 9.72, 4.94, 3.2, 1.78, fill=ROSE_L, line=None, radius=0.10)
tb(s, 9.90, 5.10, 2.9, 0.28, "一个必须提醒的风险", size=13, color=ROSE, bold=True)
tb(s, 9.90, 5.34, 2.9, 1.32,
   "加长窗口能带来更多时间信息，但可用样本会减少。不控制过拟合，可能重演 GradCache 那次崩塌。",
   size=13, color=INK2, line_spacing=1.4)
notes(s, """
后续，四条路，按代价排序。

现在：九个方向排除完，结论可以写。

近期：补 H 子集、把训练步数跑满，约 1.5 天卡时。要说清楚的是，这一步主要是让数字更接近原文，不改变“信号上界”这个判断。

中期：加长上下文、引入位置感知，试图补上“第几秒”的信息。需要新方法设计，风险较高。

远期：接受 song-level 作为主指标，重新定义任务。这是取舍，不是技术问题。

一个必须提醒的风险：加长窗口确实带来更多时间信息，但可用样本数会跟着减少。如果不同时控制过拟合，很可能重演 GradCache 那次崩塌。所以中期这条路如果要走，第一步应该先把正则化和验证协议定下来，而不是先改模型。
""")

# =====================================================================
# 24 · 收尾 / 讨论
# =====================================================================
s = slide(bg_color=DARK)

tb(s, 0.95, 1.05, 8.0, 0.34, "最后", size=13, color=RGBColor(0xFB, 0xBF, 0x24), bold=True)
tb(s, 0.95, 1.42, 9.5, 0.75, "两个可以当场核验的点", size=34, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True)

chk = [
    ("生成音频只用脑电",
     "全程只以脑电作为输入，原曲没有参与生成。代码可查；也可以现场放一段生成和原曲做对比。"),
    ("数字都可复核",
     "今天报的所有数字，都来自同一测试划分、固定随机种子，训练配置和实验记录都在。"),
]
y = 2.55
for t, d in chk:
    rect(s, 0.95, y, 11.4, 1.25, fill=RGBColor(0x29, 0x25, 0x24), line=None, radius=0.10)
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(1.22), Inches(y + 0.42), Inches(0.4), Inches(0.4))
    circ.fill.solid(); circ.fill.fore_color.rgb = RGBColor(0xB4, 0x53, 0x09)
    circ.line.fill.background(); circ.shadow.inherit = False
    tb(s, 1.88, y + 0.22, 9.9, 0.36, t, size=16, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True)
    tb(s, 1.88, y + 0.66, 9.9, 0.42, d, size=12, color=RGBColor(0xB8, 0xB3, 0xAE))
    y += 1.48

bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.98), Inches(5.72), Inches(0.9), Pt(3.5))
bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0xFB, 0xBF, 0x24)
bar.line.fill.background(); bar.shadow.inherit = False
tb(s, 0.95, 5.96, 9.5, 0.9,
   "谢谢，欢迎随时打断提问 ——\n特别是“这个结论能不能推广”这类问题。", size=17, color=RGBColor(0xD6, 0xD3, 0xD1), line_spacing=1.5)
notes(s, """
最后两个可以当场核验的点。

第一，生成音频全程只以脑电为输入，原曲没有参与生成。代码可查，也可以现场对比生成结果和原曲。

第二，今天所有数字来自同一测试划分、固定随机种子，训练配置和实验记录都在，可以复核。

谢谢，欢迎提问。特别是“这个结论能不能推广”这一类——这正是我在边界那页不敢下结论的地方。
""")

# ---------- 保存 ----------
out = os.path.join(HERE, "EEG-to-Music_组会通俗版.pptx")
prs.save(out)
print("saved:", out)
print("slides:", len(prs.slides.__iter__.__self__._sldIdLst))
