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
    tb(s, 0.78, txt_top, 8.6, 0.3, eyebrow, size=11.5, color=accent, bold=True)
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
    tb(s, 0.78, 7.02, 8.0, 0.26, "EEG-to-Music 复现与边界分析 · 组会汇报", size=9, color=RGBColor(0xA8, 0xA2, 0x9E))
    tb(s, 11.0, 7.02, 1.55, 0.26, "2026.12", size=9, color=RGBColor(0xA8, 0xA2, 0x9E), align=PP_ALIGN.RIGHT)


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
          font_size=12, row_h=None, zebra=True, first_col_bold=False):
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
tb(s, 0.95, 2.42, 8.2, 1.55,
   "把脑电波\n“翻译”成音乐", size=50, color=RGBColor(0xFA, 0xF9, 0xF7), bold=True, line_spacing=1.15)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.98), Inches(4.34), Inches(1.15), Pt(4))
bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0xFB, 0xBF, 0x24)
bar.line.fill.background(); bar.shadow.inherit = False
tb(s, 0.95, 4.62, 7.6, 0.9,
   "一次论文复现，和一个“为什么没追上”的回答", size=18, color=RGBColor(0xD6, 0xD3, 0xD1), line_spacing=1.5)
tb(s, 0.95, 6.25, 8.0, 0.34, "2026 年 12 月  ·  组会分享  ·  面向非本方向同学",
   size=11, color=RGBColor(0x78, 0x71, 0x6C))
notes(s, """
各位好，今天讲的内容是：怎么把人的脑电波翻译成音乐。

先说清楚这是什么问题。人在听歌的时候，大脑会产生电活动，在头皮上贴电极就能把它记录下来。
我们的任务是：只看这段电信号，让机器把对应的音乐生成出来。

这件事不只是好玩。它其实在回答一个很基本的问题——大脑在听音乐的时候，到底编码了多少音乐信息。
如果真能从脑电里把音乐还原出来，就说明大脑里确实存着这部分信息。

今天讲两块内容：
前半段是复现，就是把别人发表的一篇论文从头跑一遍，看能不能得到一样的结果；
后半段是复现之后我自己做的工作——四项指标里有一项没追上，我专门去查了为什么。

我尽量用大白话讲，遇到专业词会先解释再用。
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
    tb(s, 2.05, y + 0.68, 6.6, 0.42, d, size=12.5, color=MUTE)
    y += 1.46

rect(s, 0.78, 6.16, 11.78, 0.60, fill=PAPER, line=None, radius=0.08)
tb(s, 1.02, 6.30, 11.3, 0.34,
   "一句话预告：模型其实早就“认得出是哪首歌”了，卡住的是“是歌里的第几秒”。",
   size=13, color=INK2, bold=True)
notes(s, """
先给一个路线图，让大家知道我们要去哪。

第一块，讲清任务本身：脑电长什么样，为什么它能变成一张表格，我们要模型输出什么。
第二块，讲模型怎么做，它是三步流水线，我会给每一步一个生活化的类比。
第三块也是今天最重的一块：四项指标里有一项没追上，我去查了原因，最后得到的结论跟一开始猜的完全不一样。

如果只记一句话，请记住底下这句：模型其实早就认得出是哪首歌了，它卡住的地方是——这是歌里的第几秒。
""")

# =====================================================================
# 03 · 章节一
# =====================================================================
s = slide(bg_color=DARK)
section(s, "01", "这是什么任务？", "先认识脑电，再认识这道题到底在考什么", accent=AMBER)
notes(s, """
第一部分，先把任务讲清楚。后面所有讨论都建立在这一页的规格上，所以这部分不能跳。
""")

# =====================================================================
# 04 · 脑电是什么
# =====================================================================
s = slide()
head(s, "从哪里开始  ·  脑电", "脑电：给大脑做一次“录音”", num=4, accent=AMBER)
picture(s, "01_eeg_cap.png", 0.55, 1.62, w=8.35)
# 右侧解释卡
cards = [
    ("125 个电极", "贴在头皮上，像 125 个麦克风\n同时监听大脑的不同位置"),
    ("每秒 125 次", "每个电极每秒钟记 125 个数字\n（这个频率叫 125Hz）"),
    ("所以是“表格”", "1 秒脑电 = 125 行 × 125 列\n不是一条曲线，是一张数字表格"),
]
y = 1.72
for t, d in cards:
    tb(s, 9.28, y, 3.4, 0.34, t, size=15.5, color=AMBER, bold=True)
    tb(s, 9.28, y + 0.40, 3.45, 0.72, d, size=11.2, color=INK2, line_spacing=1.55)
    y += 1.42

rect(s, 0.78, 6.30, 11.78, 0.55, fill=AMBER_L, line=None, radius=0.08)
tb(s, 1.02, 6.42, 11.3, 0.3,
   "类比：不是给大脑拍视频，而是同时收到 125 个“收音机频道”的信号，再拼成一张表。",
   size=11.8, color=AMBER, bold=True)
notes(s, """
先认识脑电。

想象在头皮上贴 125 个小电极，每个电极就像一个麦克风，记录它下面那块大脑的电活动。
每个电极每秒钟记录 125 次，这个频率叫 125 赫兹。

关键点来了：我们取 1 秒钟的数据，就得到 125 行、125 列的一张表，一共 15600 个数字。
注意它不是我们平时看到的那种一条波浪线，而是一张二维的表：横轴是时间，纵轴是电极位置。

右边那张热力图就是这个意思，颜色深浅代表信号强弱。
所以后面我说“一段脑电”，大家脑子里要浮现的是一张表，不是一条线。
""")

# =====================================================================
# 05 · 任务定义
# =====================================================================
s = slide()
head(s, "从哪里开始  ·  任务", "任务：只看脑电，把音乐“猜”回来", num=5, accent=AMBER)
picture(s, "02_task.png", 0.55, 1.75, w=8.6)

tb(s, 9.35, 1.80, 3.4, 0.34, "为什么这件事值得做", size=14, color=TEAL, bold=True)
tb(s, 9.35, 2.20, 3.45, 2.6,
   "如果只凭脑电就能把音乐还原出来，说明大脑里确实“存着”这些信息。\n\n这是一个反向验证：知道了大脑编码了什么，才有可能进一步谈解码。",
   size=11.2, color=INK2, line_spacing=1.6)

rect(s, 0.78, 5.62, 11.78, 1.22, fill=PAPER, line=None, radius=0.10)
tb(s, 1.05, 5.76, 11.2, 0.32, "数据从哪来", size=11.5, color=AMBER, bold=True)
tb(s, 1.05, 6.08, 11.3, 0.66,
   "公开数据集 NMED：让人戴电极听完整首歌，同步记录脑电和音乐。T 子集 10 首歌 / 20 人，H 子集 4 首歌 / 48 人。\n训练集和测试集按 95 : 5 随机划分，随机种子固定，保证可复现。",
   size=11.2, color=INK2, line_spacing=1.5)
notes(s, """
这一页把输入输出讲清楚。

输入是脑电，输出是一段 2.5 秒左右的音频。中间那个方框就是我们要训练的模型。

这里有个误解要提前澄清：我们不是“把原曲解码出来”。原曲的信息量远比脑电大得多，不可能一比一还原。
我们要做的是“重建相似的氛围”——节奏、曲风、情绪能对得上，就已经是很有意义的结果了。这一点后面还会再强调。

为什么值得做？因为它是一个反向验证。如果只看脑电能还原出音乐，说明大脑里确实编码了这些信息。
这就是神经科学里说的“解码”，它是理解大脑编码方式的一种手段。

数据用的是公开的 NMED 数据集，已经有人做过完整的采集：让人戴电极听完整首歌，脑电和音乐同步记录。
训练测试按 95 比 5 划分，种子固定，所以今天报的所有数字都可以复现。
""")

# =====================================================================
# 06 · 章节二
# =====================================================================
s = slide(bg_color=DARK)
section(s, "02", "模型怎么做到的", "三步：读懂脑电 → 对上音乐 → 画出声音", accent=TEAL)
notes(s, """
第二部分，讲方法。整个方法是一个三步流水线。
我会用三个生活化的类比来讲，不涉及公式。
""")

# =====================================================================
# 07 · 三阶段总览
# =====================================================================
s = slide()
head(s, "方法  ·  全貌", "三步走：先学语言，再做翻译，最后开口说", num=7, accent=TEAL)
picture(s, "03_pipeline.png", 0.55, 1.60, w=8.5)

tb(s, 9.35, 1.72, 3.45, 0.34, "为什么要拆成三步", size=14, color=TEAL, bold=True)
tb(s, 9.35, 2.12, 3.45, 2.9,
   "脑电信噪比低、数据又少。\n\n一步到位训练一个“脑电直接到音乐”的大模型，数据根本不够。\n\n拆成三步，每步只解决一个明确的小问题，还能复用成熟方法。",
   size=11.2, color=INK2, line_spacing=1.6)

rect(s, 0.78, 6.12, 11.78, 0.72, fill=TEAL_L, line=None, radius=0.08)
tb(s, 1.02, 6.22, 11.3, 0.5,
   "三个阶段吃的“训练信号”不一样：① 完全不用标签；② 靠成对关系；③ 靠回归拟合。—— 这个差别后面会用到。",
   size=11.6, color=TEAL, bold=True, line_spacing=1.4)
notes(s, """
整个方法拆成三步，我用学外语来类比：

第一步，预训练，相当于“背单词、练语感”。只给脑电，不给音乐，让模型先学会怎么读这个信号。
第二步，对齐，相当于“做翻译练习”。把成对的脑电和音乐一起喂进去，让模型知道哪段脑电对应哪段音乐。
第三步，生成，相当于“开口说话”。前两步只会从库里找最像的，我们想让它生成新音频，所以再学一个映射，把脑电变成生成器能理解的条件。

为什么拆三步？因为脑电信噪比低、数据又少。一步到位训练一个“脑电直接到音乐”的大模型，数据根本不够，
模型学不动。拆开之后，每一步只解决一个明确的小问题，而且每一步都能复用别人已经做好的成熟工具。

时间上，第一步最贵，四十万步、七个小时；第二步三小时；第三步生成本身只要几秒钟。
""")

# =====================================================================
# 08 · 预训练
# =====================================================================
s = slide()
head(s, "方法  ·  第一步", "预训练：学生做题，老师给参考答案", num=8, accent=AMBER)
picture(s, "04_teacher_student.png", 0.55, 1.60, w=8.6)

tb(s, 9.42, 1.72, 3.4, 0.34, "为什么需要这一步", size=14, color=AMBER, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.5,
   "脑电噪声很大，直接学“脑电配音乐”太难，模型学不动。先让它单纯地看大量脑电，学会提特征。",
   size=11.2, color=INK2, line_spacing=1.6)

rect(s, 9.30, 3.72, 3.5, 1.30, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.50, 3.84, 3.15, 0.3, "关键词：表征坍缩", size=10.8, color=ROSE, bold=True)
tb(s, 9.50, 4.14, 3.15, 0.78,
   "如果老师和学生都能随便改，两边会“合谋”：输出什么都一样，看着学会了，其实什么也没学到。",
   size=10.2, color=INK2, line_spacing=1.45)

rect(s, 9.30, 5.18, 3.5, 1.05, fill=PAPER, line=None, radius=0.08)
tb(s, 9.50, 5.28, 3.15, 0.3, "本项目的实测", size=10.8, color=AMBER, bold=True)
tb(s, 9.50, 5.58, 3.15, 0.55,
   "预训练损失 6.37 → 0.13，学生把老师学得很透。",
   size=10.2, color=INK2, line_spacing=1.45)

rect(s, 0.78, 6.45, 11.9, 0.42, fill=None, line=None)
tb(s, 0.78, 6.45, 11.9, 0.34,
   "论文的看家设计：卷积只在时间方向滑动，不跨电极 —— 让 125 个电极各自独立编码，直到后面的注意力层才“开会交流”。",
   size=10.8, color=MUTE)
notes(s, """
第一步，预训练。核心一句话：没有老师教，就让模型自己给自己出题。

办法是“自蒸馏”。拿同一段脑电，切出两种视角：老师看大块（信息完整），学生看小块（信息残缺，还要丢掉 60% 的电极）。
学生的任务是：猜出老师看了完整信息之后会给出什么样的表示。

打个比方：老师看整张考卷，学生只看每道题的一小半，还得答得和老师一样。逼着学生学会“从残缺信息还原全局理解”。

这里有个必答的问题：为什么老师不训练？
因为如果两边都能自由调整，模型会找到一个偷懒的解：不管输入什么，两边都输出同一个东西。这样“猜得准”这个目标轻松达成，但实际什么都没学到。这个现象叫表征坍缩。
所以老师的参数是用学生参数的滑动平均来更新的——相当于一个“慢半拍但更稳的你”。学生每进步一点，老师慢慢跟上。这就堵住了合谋的路。

另外还有两个小开关配合：中心化防止某个维度数值独大，锐化防止老师给的答案太模糊。三个加起来，就是防作弊的三道锁。

还有一个设计值得提一句，这是论文标题里的核心贡献：第一层卷积只在时间方向上滑动，不跨越电极。
意思是 125 个电极各自独立编码，直到后面 Transformer 的注意力层才让它们互相交流。这叫“晚混合”。
为什么重要？因为脑电单电极信号极弱，如果一上来就把 125 个电极平均掉，微弱但关键的信息就被淹没了。

实测：预训练损失从 6.37 降到 0.13，学生把老师学得很透。
""")

# =====================================================================
# 09 · 对齐
# =====================================================================
s = slide()
head(s, "方法  ·  第二步", "对齐：把脑电和音乐放进同一张“地图”", num=9, accent=TEAL)
picture(s, "05_matrix.png", 0.55, 1.60, w=8.6)

tb(s, 9.42, 1.72, 3.4, 0.34, "打个比方", size=14, color=TEAL, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.3,
   "小朋友玩闪卡：图片配单词。练熟了以后，只给图片，他也能从一堆卡片里挑出对应的词。",
   size=11.2, color=INK2, line_spacing=1.6)

tb(s, 9.42, 3.55, 3.4, 0.34, "本质是选择题", size=14, color=TEAL, bold=True)
tb(s, 9.42, 3.95, 3.4, 1.05,
   "batch 有 50 条，就是“50 选 1”。\n干扰项越多，题目越难，模型学到的区分越细。",
   size=11.2, color=INK2, line_spacing=1.6)

rect(s, 9.30, 5.20, 3.5, 1.10, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.50, 5.30, 3.15, 0.3, "埋一个伏笔", size=10.8, color=AMBER, bold=True)
tb(s, 9.50, 5.60, 3.15, 0.6,
   "后面我会怀疑“batch 太小”，就是从这句“干扰项越多题目越难”来的。",
   size=10.2, color=INK2, line_spacing=1.45)
notes(s, """
第二步，对齐。这一步是整个方法的核心。

先建立直觉：小朋友玩闪卡，一张图片配一个单词。练熟以后，你只给他图片，他也能从一堆卡片里挑出对应的词。
对比学习做的就是这件事，只不过对计算机来说，图片和单词换成了脑电和音乐。

具体怎么做？一次取一批样本，比如 50 条。每段脑电经过编码器变成一个向量（我们叫“指纹”），
每段音乐也用一个现成的音频模型变成向量——注意音乐这边是冻结的，不参与训练，它就是一个固定的参照系。

然后算所有脑电和所有音乐的两两相似度，得到一个 50×50 的表。
训练目标就一句话：每一行里，对角线那个格子必须是最高分。

所以这本质上不是回归，是一道选择题。batch 有 50 条，就是 50 选 1，随机瞎猜是 2%。

这里埋一个伏笔：batch 越大，每行的选项越多，题目越难。
后面我怀疑“是不是 batch 太小导致没追上”的时候，源头就是这句话。
""")

# =====================================================================
# 10 · 生成
# =====================================================================
s = slide()
head(s, "方法  ·  第三步", "生成：从一团噪声里“显影”出音乐", num=10, accent=PURPLE)
picture(s, "06_diffusion.png", 0.55, 1.58, w=8.6)

tb(s, 9.42, 1.72, 3.4, 0.34, "怎么把脑电接进来", size=14, color=PURPLE, bold=True)
tb(s, 9.42, 2.12, 3.4, 1.35,
   "用一个最简单的线性映射（岭回归），把脑电指纹翻译成生成器能读懂的条件向量。",
   size=11.2, color=INK2, line_spacing=1.6)

rect(s, 9.30, 3.62, 3.5, 1.45, fill=PURPLE_L, line=None, radius=0.08)
tb(s, 9.50, 3.72, 3.15, 0.3, "为什么用最“土”的岭回归", size=10.8, color=PURPLE, bold=True)
tb(s, 9.50, 4.02, 3.15, 0.95,
   "数据少，复杂模型容易过拟合；对齐阶段已经把硬活干完，最后一步只需要一个稳定的线性微调。",
   size=10.2, color=INK2, line_spacing=1.45)

rect(s, 9.30, 5.22, 3.5, 1.08, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.50, 5.32, 3.15, 0.3, "必须澄清的误解", size=10.8, color=ROSE, bold=True)
tb(s, 9.50, 5.62, 3.15, 0.6,
   "这不是把原曲解码出来，而是照着条件重新画一遍。同一段脑电跑两次，结果都不一样。",
   size=10.2, color=INK2, line_spacing=1.45)
notes(s, """
第三步，生成。这一步最容易被误解，我要专门说清楚。

前两步做完，模型只会在音乐库里检索。但我们想要的是生成新音频。
做法是：先用岭回归学一个线性映射，把脑电指纹翻译成 AudioLDM 能理解的条件向量；
然后 AudioLDM 拿到这个条件，从随机噪声开始，一步步去噪，最后画出一段 2.5 秒的音频。

扩散模型的过程，就像一开始只有电视雪花点，然后一步步显影，最后出现一张有结构的照片。脑电在里面就是导演，指挥每一步往哪个方向去噪。

这里必须澄清一个误解：这不是“把原曲解码出来”，而是“照着条件重新画一遍”。有两个证据。
第一，同一段脑电跑两次，出来的音频不一样，因为初始噪声是随机的。如果真是解码，两次结果应该完全一致。
第二，信息量不够。输入是一万五千多个数字，编码之后只剩五百多维，压缩了几十倍。波形级的细节在这一步就丢掉了。

所以这个任务的目标从来不是波形还原，而是语义层面的重建。
这一点很重要，因为后面讲指标的时候你会发现，原文报的也都是语义相关的指标，没有一项是波形误差。
""")

# =====================================================================
# 11 · 评测指标
# =====================================================================
s = slide()
head(s, "怎么算“做得好”", "四项指标：两个考“像不像”，两个考“找不找得到”", num=11, accent=AMBER, tsize=27)
picture(s, "07_metrics.png", 0.55, 1.62, w=8.75)

tb(s, 9.55, 1.72, 3.3, 0.34, "两类指标", size=13.5, color=AMBER, bold=True)
rows = [
    ("生成像不像", "CLAP 分数、曲风分类\n看生成音频的语义/风格", PURPLE),
    ("检索认不认得出", "50 选 1、14 选 1\n看脑电能否找出对应音乐", TEAL),
]
y = 2.14
for t, d, c in rows:
    rect(s, 9.42, y, 3.35, 1.28, fill=WHITE, line=c, lw=1.0, radius=0.08)
    tb(s, 9.60, y + 0.12, 3.0, 0.28, t, size=11.5, color=c, bold=True)
    tb(s, 9.60, y + 0.44, 3.0, 0.72, d, size=10.2, color=INK2, line_spacing=1.45)
    y += 1.44

rect(s, 9.42, 5.02, 3.35, 1.28, fill=PAPER, line=None, radius=0.08)
tb(s, 9.60, 5.14, 3.0, 0.28, "为什么要“50 选 1”这种考法", size=11, color=AMBER, bold=True)
tb(s, 9.60, 5.46, 3.0, 0.72,
   "直接比波形没意义（生成本就不追求波形一致），用检索能公平地考“语义对不对得上”。",
   size=10, color=INK2, line_spacing=1.45)
notes(s, """
这一页把四个指标逐个说清楚，后面要反复用。

第一个，50 选 1：给一段脑电，从 50 段音乐里挑出对应的那一段。注意要求是“同一首歌的同一秒”。随机瞎猜是 2%。
第二个，14 选 1：同样的题，但候选只有 14 个（数据集一共 14 首歌），随机是 7.1%。
第三个，曲风分类：把生成的音频喂给一个 10 类的曲风分类器，看分得对不对，随机是 10%。
第四个，CLAP 分数：算生成音频和原曲在音频语义空间里的相似度，衡量“听起来像不像”，没有离散的随机基线。

四个指标考核的东西不一样。50 选 1 最严格，因为它要求精确到哪一秒；另外三个相对宽松，考的是风格或者整体像不像。

为什么要用检索这种方式来评测？因为生成本来就不追求波形一致。
如果直接比波形误差，噪声稍微错位一点，误差就爆了，但这并不代表语义不对。
检索考的是：在你的“语义指纹”空间里，这段脑电是不是离它真正的音乐最近。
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
], col_w=[3.0, 1.25, 1.25, 1.5], font_size=11.8, row_h=[0.5, 0.55, 0.55, 0.55, 0.55])

rect(s, 0.78, 4.72, 7.55, 1.35, fill=AMBER_L, line=None, radius=0.08)
tb(s, 1.02, 4.84, 7.1, 0.3, "唯一的一处妥协，主动交代", size=11.5, color=AMBER, bold=True)
tb(s, 1.02, 5.16, 7.1, 0.8,
   "原文对齐阶段 batch 用 500，本机 RTX 3090 只有 24G 显存，跑 500 直接爆显存，只能降到 128。\n这是整个复现里唯一的妥协，也是我后来所有排查的起点。",
   size=10.8, color=INK2, line_spacing=1.5)

tb(s, 8.62, 1.75, 4.3, 0.34, "当时的推理（很自然，但后来被推翻了）", size=12.5, color=ROSE, bold=True)
tb(s, 8.62, 2.15, 4.2, 1.4,
   "“对比学习靠干扰项学区分。原文 500 个干扰项，我只有 128 个，所以学得不够细。”",
   size=11.2, color=INK2, line_spacing=1.6, italic=True)
arw = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(9.35), Inches(3.48), Inches(0.30), Inches(0.36))
arw.fill.solid(); arw.fill.fore_color.rgb = RGBColor(0xD6, 0xD3, 0xD1)
arw.line.fill.background(); arw.shadow.inherit = False
tb(s, 8.62, 4.02, 4.2, 0.34, "于是接下来的问题是：", size=11, color=MUTE, bold=True)
tb(s, 8.62, 4.40, 4.2, 1.6,
   "到底是训练配置不够，还是这一项本身就更难？\n\n这两件事必须分清楚，否则调参调到最后，也不知道自己在调什么。",
   size=11.2, color=INK2, line_spacing=1.6)
notes(s, """
这一页是成绩单。

配置上，预训练四万步、batch 64；对齐三万步、batch 128。
这里有个差异要主动交代：原文对齐阶段用的是 batch 500，我们的显卡是 3090、24G 显存，跑 500 会直接爆显存，
所以只能降到 128。这是整个复现里唯一一处妥协。

成绩：CLAP 我们 0.686、原文 0.683，基本一致；14 选 1 我们 86.2、原文 69.2，大幅超过；
曲风分类 20.0 对 20.3，持平。50 选一是 36.5 对 48.7，落后 12 个百分点。

所以问题很清楚：宽松的指标我们都达标甚至超过，唯一落后的那一项，恰恰是唯一要求精确到秒的。

当时的推理很自然：对比学习靠干扰项学区分，我们只有 128 个干扰项，原文有 500 个，所以学得不够细。
于是我一开始的方向就是：想办法把 batch 撑大。

但在动手之前，我先做了一件事：把这一项指标拆开来看了看。下一页就是转折点。
""")

# =====================================================================
# 13 · 章节三
# =====================================================================
s = slide(bg_color=DARK)
section(s, "03", "为什么没追上", "把“50 选 1”拆开，答案和直觉完全相反", accent=ROSE)
notes(s, """
第三部分，也是今天最核心的部分：为什么这一项没追上。

我先说结论：我一开始猜的方向是错的，真正的瓶颈不在训练配置上。
""")

# =====================================================================
# 14 · 指标解耦
# =====================================================================
s = slide()
head(s, "转折点", "把“50 选 1”拆成两题，差距一下就出来了", num=14, accent=ROSE)
picture(s, "08_decouple.png", 0.55, 1.58, w=8.8)

tb(s, 9.5, 1.70, 3.3, 0.34, "这说明什么", size=13.5, color=ROSE, bold=True)
tb(s, 9.5, 2.10, 3.32, 2.2,
   "模型早就能认出“是哪首歌”了。\n\n真正卡住的是：这是歌里的第几秒。\n\n问题的性质一下子就变了 —— 不再是“模型能力不够”，而是“信号里到底有没有这个信息”。",
   size=11, color=INK2, line_spacing=1.6)

rect(s, 9.38, 4.48, 3.5, 0.95, fill=TEAL_L, line=None, radius=0.08)
tb(s, 9.56, 4.58, 3.15, 0.28, "排序上看也很一致", size=10.5, color=TEAL, bold=True)
tb(s, 9.56, 4.86, 3.15, 0.5,
   "正确答案的 top-5 命中 91.3%，top-10 命中 97.4%：几乎总在前几名，只是不一定是第一名。",
   size=9.6, color=INK2, line_spacing=1.4)

rect(s, 9.38, 5.56, 3.5, 0.95, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.56, 5.66, 3.15, 0.28, "还有个更直接的数字", size=10.5, color=ROSE, bold=True)
tb(s, 9.56, 5.94, 3.15, 0.5,
   "63.6% 的样本里，正确配对的相似度反而低于同歌的其他片段。",
   size=9.6, color=INK2, line_spacing=1.4)
notes(s, """
这一页是整个报告的转折点。

我一开始的判断很自然：是不是代码写错了，或者训练不够。为了定位，我做了一件事：
把 50 选 1 这个指标，用两种算法分别算一遍。

第一种叫 pair-acc，就是原来那个严格的定义：必须检索到同一首歌的同一秒。结果是 36.2%。
第二种叫 song-acc，放宽一点：只要检索到同一首歌就行，不要求是哪一秒。结果是 94.5%。

两者差了将近 60 个百分点。这个差距说明什么？
说明模型其实早就能认出是哪首歌了。它卡住的地方，是“这是歌里的第几秒”。

打个比方：你能一眼认出这是张三，但考试要求你认出这是他上周二下午三点拍的那张特定照片。
认人没问题，认出具体哪一张很难。

从排序上看也一致：正确答案的 top-5 命中率 91.3%，top-10 是 97.4%，也就是说正确答案几乎总在前几名，只是不一定是第一名。
更直接的一个数字：63.6% 的样本里，正确配对的相似度反而低于同一首歌的其他片段。

到这一步，问题的性质就变了：不再是模型能力不够，而是信号里到底有没有这个信息。
""")

# =====================================================================
# 15 · 类比页
# =====================================================================
s = slide()
head(s, "换一种说法", "认得出是谁，认不出是哪一张", num=15, accent=ROSE)
picture(s, "11_analogy.png", 0.55, 1.58, w=9.0)

tb(s, 9.75, 1.75, 3.1, 0.34, "为什么“认第几秒”这么难", size=12.5, color=ROSE, bold=True)
tb(s, 9.75, 2.15, 3.12, 2.0,
   "“是哪首歌”考的是风格、节奏、音色 —— 1 秒里信息充足。\n\n“是第几秒”考的是细粒度的时间锚定 —— 1 秒脑电里这点信息本就稀薄。",
   size=10.8, color=INK2, line_spacing=1.6)

rect(s, 9.65, 4.30, 3.4, 1.05, fill=PAPER, line=None, radius=0.08)
tb(s, 9.83, 4.40, 3.05, 0.28, "分布上的表现", size=10.5, color=AMBER, bold=True)
tb(s, 9.83, 4.68, 3.05, 0.6,
   "同一首歌相邻 1 秒的脑电片段，在模型眼里相似度非常高，高到足以盖过正确配对。",
   size=9.6, color=INK2, line_spacing=1.45)

rect(s, 9.65, 5.47, 3.4, 1.0, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.83, 5.57, 3.05, 0.28, "所以真正的问法是", size=10.5, color=ROSE, bold=True)
tb(s, 9.83, 5.85, 3.05, 0.55,
   "不是“怎么把模型调强”，而是“1 秒脑电里到底有没有这个信息”。",
   size=9.6, color=INK2, line_spacing=1.45)
notes(s, """
换一种更直白的说法，帮助大家记住这个区分。

同一个模型，两道题：
第一道，认人。看到正脸，一眼认出这是张三。模型做到 94.5%。
第二道，认照片。要求你认出这是张三上周二下午三点零五分拍的那张侧脸照。模型只有 36.2%。

认人靠的是“气质”——整体风格、轮廓、给人的感觉。认到具体某一张，靠的是“编号”——细粒度的时间标记。
而脑电里，恰恰缺后者。

从数据上也能看到这一点：同一首歌相邻一秒的脑电片段，在模型眼里相似度非常高，
高到 63.6% 的样本里，同歌的其他片段比正确配对还要“像”。

所以真正该问的问题变了：
不是“怎么把模型调得更强”，而是“1 秒脑电里到底有没有这个信息”。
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
    tb(s, x + 0.28, 1.90, 3.2, 0.28, tag, size=10.5, color=c, bold=True)
    tb(s, x + 0.28, 2.22, 3.3, 0.75, t, size=14.5, color=INK, bold=True, line_spacing=1.3)
    tb(s, x + 0.28, 3.05, 3.3, 0.95, d, size=10.5, color=INK2, line_spacing=1.55)
    x += 4.0

rect(s, 0.78, 4.42, 11.78, 1.32, fill=PAPER, line=None, radius=0.10)
tb(s, 1.05, 4.54, 2.6, 0.3, "GradCache 那次实验的细节", size=11, color=AMBER, bold=True)
tb(s, 1.05, 4.86, 11.3, 0.78,
   "训练集准确率 99%，测试集 16%，两者差 0.83 —— 这是典型的过拟合：模型把训练集背下来了，一到新数据就崩。\n所以 batch 更大反而更差，不是因为容量不够，而是因为模型记东西记过头了。连“认歌”都从 94.5% 掉到 55%。",
   size=10.8, color=INK2, line_spacing=1.5)

tb(s, 0.78, 6.06, 11.8, 0.6, "→ 负样本量这个方向，可以排除。", size=17, color=ROSE, bold=True)
notes(s, """
第一个要排除的怀疑，就是 batch 太小。逻辑很顺：对比学习靠干扰项学区分，
我们只有 128 个干扰项，原文有 500 个，所以学得不够细。

但这个解释有三条证据反对。

第一，如果干扰项真的不够，模型不可能认出是哪首歌。但它的 song-acc 是 94.5%，跨歌区分早就够了。

第二，我做了个实验，用 GradCache 这个技术，把真实的 batch 硬提到 500，也就是原文的配置。
如果假设成立，指标应该涨。结果是反而掉到 16.3%。

第三，又试了 memory bank，就是把历史样本存起来当额外的干扰项，相当于把干扰项数量也扩大了。结果掉到 28.9%。

再看 GradCache 那个实验的细节：训练集准确率 99%，测试集 16%，差 0.83。
这是典型的过拟合——模型把训练集背下来了，所以训练时全对，一到新数据就崩。
这也解释了为什么 batch 更大反而更差：不是容量不够，是模型记东西记过头了。

所以负样本量这个方向可以排除。
""")

# =====================================================================
# 17 · sim-gap 分布
# =====================================================================
s = slide()
head(s, "诊断", "换个角度看：正确配对常常输给“同歌的邻居”", num=17, accent=ROSE)
picture(s, "09_simgap.png", 0.42, 1.78, w=9.45)

tb(s, 9.85, 1.72, 3.05, 0.34, "怎么读这张图", size=12.5, color=ROSE, bold=True)
tb(s, 9.85, 2.12, 3.02, 2.3,
   "横轴 = 正确配对的相似度 减去 最强“同歌干扰”的相似度。\n\n竖线右边代表“正确配对赢了”，左边代表“输给了同歌的邻居”。\n\n六成以上的样本落在左边。",
   size=10.5, color=INK2, line_spacing=1.55)

rect(s, 9.75, 4.55, 3.15, 1.22, fill=PAPER, line=None, radius=0.08)
tb(s, 9.92, 4.66, 2.85, 0.28, "这不是“差一点”", size=10.5, color=AMBER, bold=True)
tb(s, 9.92, 4.94, 2.85, 0.74,
   "正确答案排第 2、第 3 很常见；关键是第一名经常是同歌的另一个片段。",
   size=9.6, color=INK2, line_spacing=1.45)

tb(s, 9.85, 5.98, 3.05, 0.55,
   "→ 模型学的不是“秒”，而是“歌”。", size=11.5, color=ROSE, bold=True)
notes(s, """
这一页是另一个角度：不看准确率，看相似度的分布。

横轴是“正确配对的相似度”减去“最强同歌干扰的相似度”。
如果这个值是正的，说明正确配对赢了；是负的，说明输给了同一首歌的其他片段。

六成以上的样本落在左边，也就是负的。这非常直接地说明：
模型在相似度空间里，把“同一首歌的不同时刻”放得比“正确的配对”还要近。

换句话说，模型学到的表征，主要是“歌级”的：它先抓住了这首歌的整体气质，但同一首歌内部的时间差异被压掉了。

这不是“差一点”的问题——正确答案经常排第二第三，但第一名往往是同一首歌的另一个片段。
""")

# =====================================================================
# 18 · 消融设计
# =====================================================================
s = slide()
head(s, "排查", "排除了 batch，还剩哪些嫌疑人？", num=18, accent=AMBER)

tb(s, 0.78, 1.66, 7.3, 0.4, "方法是控制变量：每次只改一个东西，其他全部冻结", size=14, color=INK, bold=True)
tb(s, 0.78, 2.12, 7.3, 0.9,
   "就像修车：怀疑轮胎、发动机、油品，一次只换一个，才能知道到底是谁的问题。每组训练都跑同样的数据、同样的评估脚本。",
   size=11, color=INK2, line_spacing=1.55)

table(s, 0.78, 3.14, 7.35, 2.55, [
    ["消融点", "改什么", "想验证的猜想"],
    ["聚合方式", "求平均 → 取最大", "是不是求平均把信息压没了"],
    ["窗口长度", "1 秒 → 2 秒", "是不是上下文不够"],
    ["切片大小", "patch 50 → 25", "是不是时间分辨率太粗"],
], col_w=[1.35, 2.0, 3.3], font_size=11.2, row_h=[0.52, 0.62, 0.62, 0.62])

tb(s, 0.78, 6.02, 7.35, 0.55,
   "判定标准：提升超过 3 个百分点才算有效，低于算持平。这一步不是为了找更好的配置，而是逐一排除可能性。",
   size=10.5, color=MUTE, line_spacing=1.45)

bx, by = 8.52, 1.66
rect(s, bx, by, 4.05, 2.28, fill=PAPER, line=None, radius=0.10)
tb(s, bx + 0.26, by + 0.16, 3.55, 0.32, "patch25：设计得最干净的一组", size=12, color=AMBER, bold=True)
tb(s, bx + 0.26, by + 0.54, 3.55, 1.6,
   "把时间碎片从 2 个增加到 5 个，而可用样本数保持不变（66131 条）。\n\n这样就把“时间分辨率”和“数据量”两个因素彻底分开了。",
   size=10.3, color=INK2, line_spacing=1.5)

rect(s, bx, by + 2.48, 4.05, 1.75, fill=ROSE_L, line=None, radius=0.10)
tb(s, bx + 0.26, by + 2.62, 3.55, 0.32, "为什么不能直接拉长窗口", size=12, color=ROSE, bold=True)
tb(s, bx + 0.26, by + 3.00, 3.55, 1.1,
   "窗口拉长，时间信息是多了，但可用样本数会跟着减半。两个因素混在一起，就说不清是谁的功劳。",
   size=10.3, color=INK2, line_spacing=1.5)
notes(s, """
排除了 batch 之后，还剩很多可调的东西。这一页讲怎么系统地排查。

方法是控制变量，也就是每次只改一个东西，其他全部保持不动，看指标怎么变。
这个做法的好处是，如果指标变了，你能确定是这个变量造成的，而不是别的因素混进来。
就像修车，你怀疑轮胎、发动机、油品，一次只换一个，才能知道到底是谁的问题。

我们设了三个消融点，分别对应三个环节：
第一个是聚合方式，把求平均换成取最大，看是不是聚合把信息压没了；
第二个是窗口长度，从一秒拉到两秒，看是不是上下文不够；
第三个是切片大小，从 50 降到 25，看是不是时间分辨率太粗。

判断标准是：指标提升超过三个百分点才算有效，低于这个数算持平。

这里特别说一下 patch25 这一组，是我们设计得最干净的一个。
它把时间上的碎片数从 2 个增加到 5 个，而可用的样本数量保持不变，还是六万六千多条。
这样就分离了“时间分辨率”和“数据量”两个因素。
因为如果把窗口直接拉长，时间信息是多了，但样本数会跟着减半，两个因素混在一起，说不清是谁的功劳。

要提醒一点：这一步的目的不是找更好的配置，而是逐一排除可能性。所以预期大多是负结果，这本身也是信息。
""")

# =====================================================================
# 19 · 消融结果
# =====================================================================
s = slide()
head(s, "排查", "三组改完全部下降，基线反而最高", num=19, accent=ROSE)
picture(s, "12_ablation.png", 0.55, 1.75, w=8.7)

tb(s, 9.55, 1.72, 3.3, 0.34, "关键看最后那列", size=12.5, color=ROSE, bold=True)
tb(s, 9.55, 2.12, 3.32, 1.5,
   "训练集和测试集的差都小于 0.06 —— 说明不是训练不够，也不是过拟合，就是单纯地变差了。",
   size=10.8, color=INK2, line_spacing=1.55)

rect(s, 9.43, 3.72, 3.5, 1.55, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.61, 3.83, 3.15, 0.28, "patch25 的结论", size=10.8, color=AMBER, bold=True)
tb(s, 9.61, 4.13, 3.15, 1.05,
   "在样本量完全不变的前提下，只是把时间切得更细，指标依然下降。\n→ 时间分辨率不是瓶颈。",
   size=10, color=INK2, line_spacing=1.45)

rect(s, 9.43, 5.42, 3.5, 1.0, fill=ROSE_L, line=None, radius=0.08)
tb(s, 9.61, 5.52, 3.15, 0.28, "统一解释", size=10.8, color=ROSE, bold=True)
tb(s, 9.61, 5.80, 3.15, 0.55,
   "为什么这些“改进”全都无效：它们都作用在可调环节，没有一条能补上“片段级时间锚定”需要的信息。",
   size=9.6, color=INK2, line_spacing=1.4)
notes(s, """
三组结果全部低于基线。

聚合改成取最大，掉到 29.7%；窗口拉到两秒，掉到 26.6%；切片改细，掉到 31.4%。基线是 36.2%。

关键要看最后一列，也就是训练集和测试集的差距。三组分别是 0.02、0.04、0.02，都很小。
这说明什么？说明这些实验并不是训练不够或者过拟合，它们就是单纯地变差了。
也就是说，这些环节本来就不是瓶颈。

重点说一下切片那个实验。它把时间上的碎片数从 2 个增加到 5 个，而可用的样本数量保持不变。
这样就分离了“时间分辨率”和“数据量”两个因素。
结果切细之后指标还是降，那就排除了时间分辨率这个解释。

这也统一解释了此前所有“改进”为什么全部无效：
负样本量、损失函数形式、编码器底座、对齐目标、聚合方式、窗口长度、切片粒度——
它们都作用在可调环节上，没有一条能补上“片段级时间锚定”所需的信息。
""")

# =====================================================================
# 20 · 排除清单
# =====================================================================
s = slide()
head(s, "排查", "把九个方向并排看：没有一条路走通", num=20, accent=ROSE)
picture(s, "10_exclusions.png", 0.18, 1.66, w=9.3)

tb(s, 9.6, 1.70, 3.25, 0.34, "合起来看覆盖面", size=12.5, color=ROSE, bold=True)
tb(s, 9.6, 2.10, 3.28, 2.0,
   "负样本量、损失函数形式、编码器结构、对齐目标、聚合方式、窗口长度、切片粒度、数据增强 —— 全部逐项排除。",
   size=10.8, color=INK2, line_spacing=1.55)

rect(s, 9.48, 4.32, 3.45, 1.28, fill=TEAL_L, line=None, radius=0.08)
tb(s, 9.66, 4.43, 3.1, 0.28, "数据侧也试过", size=10.5, color=TEAL, bold=True)
tb(s, 9.66, 4.71, 3.1, 0.8,
   "用 CVAE 合成脑电做数据增强（Concept2Brain 范式）。合成信号像脑电，但守不住与音乐的配对，等于稀释配对信息。",
   size=9.4, color=INK2, line_spacing=1.4)

tb(s, 9.6, 5.86, 3.28, 0.6,
   "→ 剩下的差异，只能归因到信号本身。", size=11.5, color=ROSE, bold=True)
notes(s, """
把九个方向并排放在一页，是为了让大家看到覆盖面。

负样本数量、记忆库、聚合方式、窗口长度、切片大小、损失函数形式、对齐目标、编码器底座、数据增强。
九条路，九次“对症下药”，全部没有超过基线。

特别说一下最后一条，数据增强。这是从数据侧下手的一个尝试：
训一个生成模型，用“音乐特征 + 被试编号”去合成脑电，拿合成样本扩充训练集。
结果是：合成的信号确实长得像脑电（重建相关 0.79），但它守不住配对关系——把音乐条件整个置零，重建质量几乎不变。
也就是说，生成模型学到的是“被试条件下的脑电通用形状”，不是“这段音乐对应的脑电”。
合成样本混进来，只会稀释配对信息。

九条路都走不通，能剩下的解释就只有一个了：差异不在可调环节，在信号本身。
""")

# =====================================================================
# 21 · 结论
# =====================================================================
s = slide()
head(s, "结论", "两条结论，一句自我定位", num=21, accent=TEAL)
picture(s, "13_ceiling.png", 0.50, 1.55, w=8.7)

tb(s, 9.6, 1.72, 3.25, 0.34, "结论一", size=12.5, color=TEAL, bold=True)
tb(s, 9.6, 2.10, 3.28, 1.4,
   "50 选 1 的上限，由“1 秒窗口内片段的可分辨性”决定，不由训练配置决定。",
   size=11, color=INK2, line_spacing=1.55, bold=True)

tb(s, 9.6, 3.42, 3.25, 0.34, "结论二", size=12.5, color=TEAL, bold=True)
tb(s, 9.6, 3.80, 3.28, 1.4,
   "song-acc 的 94.5%，才是这套系统在当前信号条件下真正能做到的水平。",
   size=11, color=INK2, line_spacing=1.55, bold=True)

rect(s, 9.48, 5.28, 3.45, 1.15, fill=AMBER_L, line=None, radius=0.08)
tb(s, 9.66, 5.38, 3.1, 0.28, "和原文差距怎么解释", size=10.5, color=AMBER, bold=True)
tb(s, 9.66, 5.66, 3.1, 0.7,
   "倾向于是评估设置不同 / 原文用了更长的上下文建模，不是单纯 batch 大小。这一条属于推测，没有完全证实。",
   size=9.3, color=INK2, line_spacing=1.4)
notes(s, """
把前面的东西合起来，得到两条结论。

第一条，50 选 1 的上限，是由窗口内片段的“可分辨性”决定的，不是由训练配置决定的。
换句话说，一秒钟的脑电里，“这是第几秒”这个信息本身就很少，模型再强也变不出来。

第二条，song-acc 的 94.5%，才是这套系统在当前信号条件下真正能做到的水平。

最后说一句和原文的关系，这里我保持克制：
原文是 48.7，我们是 36.5，这 12 个百分点的差距，我倾向于解释为评估设置不同，或者原文用了更长的上下文建模，而不是单纯的 batch 大小。
这一条我没办法完全证实，属于推测，大家如果有想法可以讨论。
""")

# =====================================================================
# 22 · 局限与诚实交代
# =====================================================================
s = slide()
head(s, "边界", "主动交代：三个容易被问倒的地方", num=22, accent=AMBER)
picture(s, "14_not_original.png", 0.55, 1.62, w=8.8)

tb(s, 9.6, 1.72, 3.25, 0.34, "还有三条边界", size=12.5, color=AMBER, bold=True)
lim = [
    "结论只在 NMED 数据集、1 秒窗口下成立",
    "没有做跨被试泛化实验（换个人会怎样不清楚）",
    "没有主观听感评测，CLAP 只是近似",
]
y = 2.14
for t in lim:
    tb(s, 9.6, y, 0.22, 0.3, "·", size=14, color=AMBER, bold=True)
    tb(s, 9.86, y, 3.0, 0.66, t, size=10.4, color=INK2, line_spacing=1.5)
    y += 0.72

rect(s, 9.48, 4.42, 3.45, 2.0, fill=PAPER, line=None, radius=0.10)
tb(s, 9.66, 4.54, 3.1, 0.3, "为什么要把这些说清楚", size=11, color=INK2, bold=True)
tb(s, 9.66, 4.86, 3.1, 1.45,
   "复现的价值在于“诚实”：哪里一致、哪里妥协、哪里做不到，都要能指得出来。\n否则结论会被过度使用。",
   size=9.8, color=INK2, line_spacing=1.5)
notes(s, """
这一页是我主动交代的几个点，都是答辩时容易被问到的。

第一，batch 为什么是 128：原文 500，本机 3090 的 24G 显存放不下。这是唯一的妥协，不回避。

第二，音乐编码器用的是什么：论文描述用 CLAP，但代码默认是 Whisper。我按代码默认复现，另外也做了 CLAP 的对照实验，两者持平。
这个细节要说清楚，因为审稿人或者同学对着代码看会发现。

第三，生成的是原曲吗：不是。输入一万五千多维压到五百多维，同一输入两次生成的结果都不一样。任务是语义级重建，不是波形复刻。

另外还有三条边界：
结论只在 NMED 这一个数据集、1 秒窗口这个设定下成立，换数据集或者换窗口长度，结论未必成立；
没有做跨被试的泛化实验，也就是换一个没见过的人，效果会怎样还不清楚；
再就是没有做主观听感评测，CLAP 和人的主观感受相关，但不等价。

为什么要把这些说清楚？因为复现的价值在于诚实：哪里一致、哪里妥协、哪里做不到，都要能指得出来。否则结论会被过度使用。
""")

# =====================================================================
# 23 · 后续方向
# =====================================================================
s = slide()
head(s, "下一步", "往哪走：四条路，按代价从低到高", num=23, accent=TEAL)
picture(s, "15_roadmap.png", 0.45, 1.86, w=9.1)

tb(s, 9.85, 1.72, 3.0, 0.34, "每条的代价", size=12.5, color=TEAL, bold=True)
plan = [
    ("现在", "已排除九条，结论可写", TEAL),
    ("近期", "补数据 + 跑满步数，约 1.5 天", AMBER),
    ("中期", "需要新方法设计，风险较高", PURPLE),
    ("远期", "重新定义任务，是取舍问题", ROSE),
]
y = 2.14
for t, d, c in plan:
    tb(s, 9.85, y, 0.75, 0.28, t, size=10, color=c, bold=True)
    tb(s, 10.6, y, 2.3, 0.55, d, size=9.8, color=INK2, line_spacing=1.4)
    y += 0.74

rect(s, 9.72, 5.12, 3.2, 1.32, fill=ROSE_L, line=None, radius=0.10)
tb(s, 9.90, 5.24, 2.9, 0.28, "一个必须提醒的风险", size=10.2, color=ROSE, bold=True)
tb(s, 9.90, 5.54, 2.9, 0.82,
   "加长窗口确实带来更多时间信息，但可用样本数会跟着减少。不控制过拟合，很可能重演 GradCache 那次崩塌。",
   size=9.2, color=INK2, line_spacing=1.4)
notes(s, """
最后说后续方向。我按代价从低到高排了四条。

第一，现在这一步已经完成：九条路排除完，结论可以写。

第二，近期：补 NMED 的 H 子集数据，把训练步数跑满。这是最直接的路径，大约一天半的卡时。
但我要说明，这一步主要是为了让数字更接近原文，而不是为了验证我的结论——我的结论是“信号上界”，补数据不会改变这个判断。

第三，中期：加长上下文、加位置感知，试图补上“第几秒”的信号。这需要新的方法设计，风险比较高。

第四，远期：接受 song-level 作为主指标，重新定义这个任务要看什么。这是一个取舍问题，不是技术问题。

最后提一个风险：把窗口加宽确实能带来更多时间信息，但可用样本数会跟着减少。
如果不同时控制过拟合，很可能重演 GradCache 那次崩塌——batch 撑大了，反而过拟合崩了。
""")

# =====================================================================
# 24 · 收尾 / 讨论
# =====================================================================
s = slide(bg_color=DARK)

tb(s, 0.95, 1.05, 8.0, 0.34, "最后", size=12.5, color=RGBColor(0xFB, 0xBF, 0x24), bold=True)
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
    tb(s, 1.88, y + 0.66, 9.9, 0.42, d, size=11.2, color=RGBColor(0xB8, 0xB3, 0xAE))
    y += 1.48

bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.98), Inches(5.72), Inches(0.9), Pt(3.5))
bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0xFB, 0xBF, 0x24)
bar.line.fill.background(); bar.shadow.inherit = False
tb(s, 0.95, 5.96, 9.5, 0.9,
   "谢谢，欢迎随时打断提问 ——\n特别是“这个结论能不能推广”这类问题。", size=17, color=RGBColor(0xD6, 0xD3, 0xD1), line_spacing=1.5)
notes(s, """
最后说两个可以核验的点。

第一，生成出来的音频，全程只以脑电作为输入，原曲没有参与生成。
这一点可以在代码里核查，也可以现场验证——我可以放一段生成的和原曲做对比，大家听一下。
（如果条件允许，这里可以现场播放。）

第二，今天报的所有数字，都是同一个测试划分下算出来的，随机种子固定，训练配置和实验记录也都在，可以复核。

以上就是这些。谢谢大家，欢迎随时打断提问，特别是“这个结论能不能推广”这类问题——这正是我在局限那页没敢下结论的地方。
""")

# ---------- 保存 ----------
out = os.path.join(HERE, "EEG-to-Music_组会通俗版.pptx")
prs.save(out)
print("saved:", out)
print("slides:", len(prs.slides.__iter__.__self__._sldIdLst))
