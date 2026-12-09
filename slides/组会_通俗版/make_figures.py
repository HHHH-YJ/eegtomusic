# -*- coding: utf-8 -*-
"""
生成组会通俗版 PPT 的配套插图。
运行：python3 make_figures.py
输出：figures/*.png（16:9 比例，300dpi 以内，直接嵌入 pptx）
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon
from matplotlib.lines import Line2D

# ---------- 字体 ----------
# 字体随仓库携带（assets/），避免换机器 / 沙箱重启后丢字体导致中文变方块
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_CANDIDATES = [
    os.path.join(HERE, "assets", "NotoSansSC-Regular.otf"),
    os.path.expanduser("~/.fonts/NotoSansSC-Regular.otf"),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]
for _fp in FONT_CANDIDATES:
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)
        _name = fm.FontProperties(fname=_fp).get_name()
        print("font:", _name, "<-", _fp)
        break
else:
    raise SystemExit("找不到中文字体，请把 NotoSansSC-Regular.otf 放到 assets/ 下")
plt.rcParams["font.sans-serif"] = [_name, "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# ---------- 配色（暖色，呼应原 deck） ----------
INK      = "#1C1917"
INK2     = "#44403C"
MUTE     = "#78716C"
CREAM    = "#FBFAF7"
PAPER    = "#F3F0EA"
AMBER    = "#B45309"
AMBER_L  = "#F59E0B"
AMBER_P  = "#FEF3C7"
TEAL     = "#0F766E"
TEAL_L   = "#5EEAD4"
TEAL_P   = "#CCFBF1"
ROSE     = "#9F1239"
ROSE_P   = "#FFE4E6"
BLUE     = "#1E40AF"
BLUE_P   = "#DBEAFE"
GREEN    = "#15803D"
GREEN_P  = "#DCFCE7"
PURPLE   = "#6D28D9"
PURPLE_P = "#EDE9FE"
GREY_P   = "#E7E5E4"


def new_fig(w=12.8, h=6.6, facecolor=CREAM):
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor=facecolor)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_facecolor(facecolor)
    return fig, ax


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("saved", p)


def box(ax, x, y, w, h, fc, ec=None, lw=1.6, r=0.12, alpha=1.0, z=2):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec if ec else fc, lw=lw, alpha=alpha, zorder=z)
    ax.add_patch(b)
    return b


def txt(ax, x, y, s, size=14.5, color=INK, weight="normal", ha="left", va="center",
        z=5, family=None, style="normal", linespacing=1.45):
    import matplotlib.patheffects as pe
    kw = {}
    if weight == "bold":
        kw["path_effects"] = [pe.withStroke(linewidth=size * 0.055, foreground=color)]
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha,
                   va=va, zorder=z, family=family, style=style,
                   linespacing=linespacing, **kw)


def arrow(ax, p1, p2, color=MUTE, lw=2.0, style="-|>", ms=16, cs="arc3,rad=0", z=3, ls="-"):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, color=color,
                        lw=lw, connectionstyle=cs, zorder=z, linestyle=ls,
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    return a


# =====================================================================
# 01 · 头皮电极 → 一张二维表
# =====================================================================
def fig_eeg_cap():
    fig, ax = new_fig(12.8, 6.4)

    # 左：头 + 电极
    cx, cy = 2.35, 3.25
    from matplotlib.patches import Wedge
    head = Circle((cx, cy), 1.72, fc="#FFF7ED", ec=INK2, lw=2.2, zorder=2)
    ax.add_patch(head)
    ax.add_patch(Wedge((cx, cy), 1.74, 62, 118, width=0.30, fc="#E7E5E4", ec=INK2, lw=1.8, zorder=3))
    # 电源符号：表示“电”
    ax.plot([cx, cx], [cy + 0.42, cy - 0.05], color=AMBER, lw=3.2, solid_capstyle="round", zorder=5)
    from matplotlib.patches import Arc
    ax.add_patch(Arc((cx, cy - 0.05), 0.85, 0.85, theta1=250, theta2=650, color=AMBER, lw=3.2, zorder=5))

    rng = np.random.default_rng(7)
    pts = []
    for r in np.linspace(0.28, 1.35, 6):
        n = max(6, int(2 * np.pi * r / 0.29))
        for k in range(n):
            a = 2 * np.pi * k / n + r * 0.7
            pts.append((cx + r * np.cos(a) * 0.98, cy + r * np.sin(a) * 0.98))
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.scatter(xs, ys, s=48, c=AMBER_L, edgecolors=AMBER, linewidths=1.1, zorder=4)
    # 高亮几个
    for idx in [3, 17, 30, 55]:
        if idx < len(pts):
            ax.scatter([pts[idx][0]], [pts[idx][1]], s=110, c=TEAL, edgecolors="white",
                       linewidths=1.4, zorder=6)
    txt(ax, cx, cy - 2.25, "头皮电极阵列", size=17, weight="bold", ha="center")
    txt(ax, cx, cy - 2.62, "约 125 个电极贴在头皮上", size=14.5, color=MUTE, ha="center")

    # 中：箭头 + 说明
    arrow(ax, (4.45, 3.6), (5.75, 3.6), color=AMBER, lw=2.6, ms=22)
    txt(ax, 5.1, 4.06, "每秒读 125 次", size=14.5, color=AMBER, ha="center", weight="bold")
    txt(ax, 5.1, 3.14, "每个电极一条曲线", size=14.5, color=MUTE, ha="center")

    # 右：二维表 125 x 125
    ax2 = fig.add_axes([0.52, 0.16, 0.44, 0.62])
    wave = np.zeros((125, 125))
    t = np.linspace(0, 4 * np.pi, 125)
    for i in range(125):
        amp = 0.4 + 1.4 * np.exp(-((i - 62) ** 2) / (2 * 38 ** 2))
        wave[i] = amp * (np.sin(1.9 * t + i * 0.06) + 0.55 * np.sin(4.7 * t + i * 0.11)
                         + 0.4 * rng.normal(0, 1, 125))
    ax2.imshow(wave, aspect="auto", cmap="YlOrBr", interpolation="bilinear")
    ax2.set_xlabel("时间 →  125 个采样点（1 秒）", fontsize=15, color=INK2)
    ax2.set_ylabel("电极通道 →  125 个", fontsize=15, color=INK2)
    ax2.set_xticks([0, 60, 124]); ax2.set_xticklabels(["0", "0.5s", "1s"], fontsize=14.5, color=MUTE)
    ax2.set_yticks([])
    for s in ax2.spines.values():
        s.set_color(INK2); s.set_linewidth(1.4)
    ax2.set_title("一段 1 秒脑电 = 125×125 的“数字表格”\n（≈15600 个数字）",
                  fontsize=15.5, color=INK, pad=10)
    save(fig, "01_eeg_cap.png")


# =====================================================================
# 02 · 任务定义
# =====================================================================
def fig_task():
    fig, ax = new_fig(12.8, 5.6)

    box(ax, 0.45, 1.55, 3.5, 2.5, AMBER_P, ec=AMBER, lw=1.6)
    txt(ax, 2.2, 3.62, "输 入", size=14.5, color=AMBER, ha="center", weight="bold")
    txt(ax, 2.2, 3.1, "脑电 EEG", size=24, ha="center", weight="bold")
    txt(ax, 2.2, 2.55, "125 通道 × 125Hz", size=14.5, color=INK2, ha="center")
    txt(ax, 2.2, 2.1, "戴电极听歌时的大脑活动", size=14.5, color=MUTE, ha="center")

    box(ax, 4.7, 1.35, 3.4, 2.9, PAPER, ec=INK2, lw=1.8)
    txt(ax, 6.4, 3.72, "模 型", size=14.5, color=MUTE, ha="center", weight="bold")
    txt(ax, 6.4, 3.1, "脑 → 音乐的\n“翻译机”", size=21, ha="center", weight="bold", va="center")
    txt(ax, 6.4, 2.18, "不是解码原曲\n而是重建相似的氛围", size=14.5, color=AMBER, ha="center", va="center")

    box(ax, 8.85, 1.55, 3.5, 2.5, TEAL_P, ec=TEAL, lw=1.6)
    txt(ax, 10.6, 3.62, "输 出", size=14.5, color=TEAL, ha="center", weight="bold")
    txt(ax, 10.6, 3.1, "一段音乐", size=24, ha="center", weight="bold")
    txt(ax, 10.6, 2.55, "2.5 秒音频（.wav）", size=14.5, color=INK2, ha="center")
    txt(ax, 10.6, 2.1, "节奏 / 曲风 / 情绪对得上", size=14.5, color=MUTE, ha="center")

    arrow(ax, (4.02, 2.8), (4.62, 2.8), color=AMBER, lw=2.8, ms=24)
    arrow(ax, (8.16, 2.8), (8.78, 2.8), color=TEAL, lw=2.8, ms=24)

    txt(ax, 6.4, 0.75, "问题：只看脑电，能不能“猜”出他刚才在听什么音乐？",
        size=15, color=INK2, ha="center", style="italic")
    save(fig, "02_task.png")


# =====================================================================
# 03 · 三阶段流水线
# =====================================================================
def fig_pipeline():
    fig, ax = new_fig(12.8, 5.9)
    cards = [
        ("① 预训练", "让模型先“读懂”脑电", "只看脑电，不给音乐\n自己给自己出题反复练", AMBER_P, AMBER, "不识字的人\n先背单词"),
        ("② 对齐", "把脑电和音乐拉到一起", "成对的一段脑电 + 一段音乐\n配对拉近、不配对的推远", TEAL_P, TEAL, "图片和单词\n玩配对口诀"),
        ("③ 生成", "把脑电“画”成新音乐", "学到脑电→音乐条件的映射\n由生成器从噪声画出音频", PURPLE_P, PURPLE, "照着感觉\n重新画一遍"),
    ]
    w, gap, y, h = 3.66, 0.48, 1.45, 3.55
    x0 = (12.8 - (3 * w + 2 * gap)) / 2
    for i, (no, title, desc, fc, ec, ana) in enumerate(cards):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, fc, ec=ec, lw=1.7)
        txt(ax, x + w / 2, y + h - 0.42, no, size=15, color=ec, weight="bold", ha="center")
        txt(ax, x + w / 2, y + h - 0.95, title, size=19, ha="center", weight="bold")
        txt(ax, x + w / 2, y + 1.74, desc, size=14.5, color=INK2, ha="center", va="center", linespacing=1.75)
        box(ax, x + 0.30, y + 0.20, w - 0.60, 1.12, "white", ec=ec, lw=1.0, r=0.08)
        txt(ax, x + w / 2, y + 0.76, "比作：\n" + ana, size=14.5, color=MUTE, ha="center", va="center", linespacing=1.35)
        if i < 2:
            arrow(ax, (x + w + 0.04, y + h / 2), (x + w + gap - 0.04, y + h / 2),
                  color=MUTE, lw=2.2, ms=18)

    yb = 0.62
    ax.plot([1.0, 11.8], [yb, yb], color="#D6D3D1", lw=3, solid_capstyle="round", zorder=1)
    for i, (lab, c) in enumerate([("40k 步 · 7 小时", AMBER), ("30k 步 · 3 小时", TEAL), ("几秒钟", PURPLE)]):
        x = x0 + i * (w + gap) + w / 2
        ax.scatter([x], [yb], s=90, c=c, zorder=4, edgecolors="white", linewidths=1.5)
        txt(ax, x, yb - 0.32, lab, size=14.5, color=MUTE, ha="center")

    save(fig, "03_pipeline.png")


# =====================================================================
# 04 · 老师—学生 自蒸馏
# =====================================================================
def fig_teacher_student():
    fig, ax = new_fig(12.8, 5.8)

    box(ax, 4.55, 4.98, 3.7, 0.64, AMBER_P, ec=AMBER, lw=1.5, r=0.1)
    txt(ax, 6.4, 5.30, "同一段脑电", size=15, ha="center", weight="bold", color=AMBER)

    # 老师分支
    arrow(ax, (4.9, 4.94), (2.55, 4.38), color=AMBER, lw=2.2, ms=20)
    box(ax, 0.50, 2.98, 4.05, 1.44, "#FFF7ED", ec=AMBER, lw=1.8)
    txt(ax, 2.52, 4.06, "老师网络（看全貌）", size=15, weight="bold", ha="center", color=AMBER)
    txt(ax, 2.52, 3.50, "2 个大视角 · 只丢 10% 电极\n→ 输出一份“参考答案”", size=14.5, color=INK2, ha="center", va="center", linespacing=1.7)

    # 学生分支
    arrow(ax, (7.9, 4.94), (10.25, 4.38), color=TEAL, lw=2.2, ms=20)
    box(ax, 8.25, 2.98, 4.05, 1.44, TEAL_P, ec=TEAL, lw=1.8)
    txt(ax, 10.27, 4.06, "学生网络（看碎片）", size=15, weight="bold", ha="center", color=TEAL)
    txt(ax, 10.27, 3.50, "8 个小视角 · 丢掉 60% 电极\n→ 从残缺信息里“猜”全貌", size=14.5, color=INK2, ha="center", va="center", linespacing=1.7)

    # 下方两条说明（各自独立，不重叠）
    txt(ax, 2.52, 2.30, "参数不直接用梯度更新\n只慢慢跟着学生做滑动平均", size=14.5, color=MUTE, ha="center", va="center", linespacing=1.8)
    txt(ax, 10.27, 2.30, "唯一被梯度训练的网络\n（要学的东西都压它身上）", size=14.5, color=MUTE, ha="center", va="center", linespacing=1.8)

    # 中间损失
    box(ax, 4.5, 1.62, 3.8, 1.15, ROSE_P, ec=ROSE, lw=1.6)
    txt(ax, 6.4, 2.45, "它俩的输出要对得上", size=14.5, weight="bold", ha="center", color=ROSE)
    txt(ax, 6.4, 1.98, "学生猜得越接近老师，越说明它\n从碎片里读懂了整段脑电", size=14.5, color=INK2,
        ha="center", va="center", linespacing=1.6)

    arrow(ax, (2.52, 2.90), (4.52, 2.32), color=AMBER, lw=2.0, ms=18, cs="arc3,rad=-0.18")
    arrow(ax, (10.27, 2.90), (8.28, 2.32), color=TEAL, lw=2.0, ms=18, cs="arc3,rad=0.18")

    # EMA 更新（走下方，避免穿过文本框）
    arrow(ax, (10.3, 2.55), (2.6, 2.55), color="#A8A29E", lw=1.6, ms=16, ls=(0, (5, 4)),
          cs="arc3,rad=0.30")
    txt(ax, 6.4, 1.30, "老师 ← 学生参数的滑动平均（学生每进步一点，老师缓慢跟上）",
        size=14.5, color=MUTE, ha="center")

    box(ax, 2.30, 0.06, 8.20, 1.02, "white", ec="#D6D3D1", lw=1.2)
    txt(ax, 6.4, 0.57, "若两边都随便更新 → 会合谋摆烂（输出全一样 = 坍缩）\n固定老师 + 中心化 + 锐化，是三个防作弊的开关",
        size=14.5, color=MUTE, ha="center", va="center", linespacing=1.35)

    save(fig, "04_teacher_student.png")


# =====================================================================
# 05 · 对比学习矩阵（4x4）
# =====================================================================
def fig_matrix_iq():
    fig, ax = new_fig(12.8, 6.6)

    # ---- 左：两张说明卡（右边界 3.97，给行标签留出 3.97~4.72 的空隙）----
    box(ax, 0.42, 3.55, 3.55, 2.52, TEAL_P, ec=TEAL, lw=1.6)
    txt(ax, 2.20, 5.72, "① 脑电变成“指纹”", size=15, weight="bold", color=TEAL, ha="center")
    txt(ax, 2.20, 4.62, "每 1 秒脑电\n→ 一串 512 个数字\n（位置相近 = 听感相似）", size=14.5,
        color=INK2, ha="center", va="center", linespacing=1.75)

    box(ax, 0.42, 0.62, 3.55, 2.52, AMBER_P, ec=AMBER, lw=1.6)
    txt(ax, 2.20, 2.79, "② 音乐也变成“指纹”", size=15, weight="bold", color=AMBER, ha="center")
    txt(ax, 2.20, 1.82, "用现成音频模型（Whisper）\n同一条音频 → 一个音乐指纹\n（这个模型不参与训练）", size=14.5,
        color=INK2, ha="center", va="center", linespacing=1.75)

    # ---- 中：4×4 相似度矩阵（4.80 ~ 8.92）----
    mx, top, cell = 4.80, 5.42, 1.03
    vals = np.array([[0.91, 0.12, -0.05, 0.21],
                     [0.08, 0.88, 0.19, -0.11],
                     [0.17, -0.03, 0.94, 0.09],
                     [-0.06, 0.14, 0.22, 0.90]])
    for r in range(4):
        for c in range(4):
            v = vals[r, c]
            diag = (r == c)
            fc, ec, lw = ("#FCA5A5", ROSE, 2.0) if diag else ((0.965, 0.965, 0.945, 1), "#E7E5E4", 0.8)
            y = top - (r + 1) * cell
            box(ax, mx + c * cell, y, cell - 0.06, cell - 0.06, fc, ec=ec, lw=lw, r=0.06)
            txt(ax, mx + (c + 0.5) * cell - 0.03, y + (cell - 0.06) / 2, f"{v:.2f}", size=14.5,
                ha="center", color="#7F1D1D" if diag else MUTE,
                weight="bold" if diag else "normal")

    for c in range(4):
        txt(ax, mx + (c + 0.5) * cell - 0.03, top + 0.30, f"音乐{c+1}", size=14.5,
            ha="center", color=AMBER, weight="bold")
    txt(ax, mx + 2 * cell, top + 0.66, "两两之间算“有多像”", size=14.5,
        ha="center", color=INK2, weight="bold")

    # 行标签：右对齐在 4.64，与左卡留出≥0.15 的空隙
    for r in range(4):
        txt(ax, 4.64, top - (r + 0.5) * cell, f"脑电{r+1}", size=14.5,
            ha="right", color=TEAL, weight="bold")

    # 图例：与矩阵底部（1.30）拉开距离
    txt(ax, mx + 2 * cell, 0.62, "红色 = 正确配对（同一个人、同一秒的脑电与音乐）",
        size=14.5, color=ROSE, ha="center")

    # ---- 右：两张结论卡（9.22 ~ 12.38）----
    bx = 9.22
    box(ax, bx, 3.62, 3.16, 2.20, "white", ec=ROSE, lw=1.6)
    txt(ax, bx + 1.58, 5.44, "训练目标", size=14.5, color=ROSE, ha="center", weight="bold")
    txt(ax, bx + 1.58, 4.55, "每一行里，\n对角线那个格子\n必须是最高分", size=14.5, ha="center",
        va="center", weight="bold", linespacing=1.7)

    box(ax, bx, 0.82, 3.16, 2.20, "white", ec=MUTE, lw=1.2)
    txt(ax, bx + 1.58, 2.64, "本质是一道选择题", size=14.5, color=INK2, ha="center", weight="bold")
    txt(ax, bx + 1.58, 1.72, "batch 有多大，\n就是“几选一”。\n真实实验里 = 50 选 1", size=14.5,
        ha="center", va="center", color=INK2, linespacing=1.7)

    save(fig, "05_matrix.png")


# =====================================================================
# 06 · 扩散生成过程
# =====================================================================
def fig_diffusion():
    fig, ax = new_fig(12.8, 5.3)
    n, w, gap, y, h = 6, 1.55, 0.56, 1.72, 2.05
    x0 = (12.8 - (n * w + (n - 1) * gap)) / 2
    labels = ["纯噪声", "", "", "", "", "一段音频"]
    rng = np.random.default_rng(3)
    for i in range(n):
        x = x0 + i * (w + gap)
        ax_ = fig.add_axes([x / 12.8, y / 5.3, w / 12.8, h / 5.3])
        t = np.linspace(0, 1, 400)
        clean = (np.sin(2 * np.pi * (3 + 2 * t) * t) * (0.55 + 0.45 * np.sin(2 * np.pi * 2 * t)))
        clean = clean / np.max(np.abs(clean))
        noise = rng.normal(0, 0.9, 400)
        a = i / (n - 1)
        sig = (1 - a) * noise + a * clean
        ax_.plot(t, sig, color=AMBER if i < n - 1 else TEAL, lw=1.6)
        ax_.set_ylim(-2.2, 2.2); ax_.set_xlim(0, 1)
        ax_.set_xticks([]); ax_.set_yticks([])
        for sp in ax_.spines.values():
            sp.set_color("#D6D3D1"); sp.set_linewidth(1.0)
        ax_.set_facecolor("white" if i == 0 else "#FFFDF8")
        if i < n - 1:
            arrow(ax, (x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2),
                  color=MUTE, lw=1.5, ms=13)
        txt(ax, x + w / 2, y + h + 0.36, labels[i], size=14.5, weight="bold",
            color=TEAL if i == n - 1 else MUTE, ha="center")

    txt(ax, 6.4, 4.62, "从“雪花噪声”里，一步步雕刻出有结构的音频", size=17, weight="bold", ha="center")
    txt(ax, 6.4, 0.98, "每一步都在“去噪” —— 就像一开始只有雪花点，慢慢显影出一张照片",
        size=14.5, color=INK2, ha="center")

    box(ax, 3.45, 0.16, 5.9, 0.5, ROSE_P, ec=ROSE, lw=1.2, r=0.08)
    txt(ax, 6.4, 0.41, "脑电在这里当“指挥棒”：每一步都告诉它往哪个方向去噪",
        size=14.5, color=ROSE, ha="center")
    save(fig, "06_diffusion.png")


# =====================================================================
# 07 · 四指标准确率 vs 随机基线
# =====================================================================
def fig_metrics():
    fig, ax = new_fig(12.8, 5.6)
    ax_ = fig.add_axes([0.105, 0.335, 0.855, 0.415])
    names = ["CLAP 分数\n（听感像不像）", "10 选 1 曲风\n（风格对不对）", "50 选 1 识别\n（精确到秒）", "14 选 1 识别\n（认歌）"]
    ours = [0.686, 0.200, 0.365, 0.862]
    paper = [0.683, 0.203, 0.487, 0.692]
    chance = [0.0, 0.10, 0.02, 1 / 14]
    x = np.arange(4) * 1.0
    bw = 0.29
    # 落后一组的浅色底带（画在柱子下面，代替穿图的箭头标注）
    ax_.axvspan(x[2] - 0.46, x[2] + 0.46, color=ROSE_P, alpha=0.55, zorder=1, lw=0)
    ax_.bar(x - bw / 2 - 0.01, ours, bw, label="本项目复现", color=AMBER, zorder=3)
    ax_.bar(x + bw / 2 + 0.01, paper, bw, label="原论文", color="#A8A29E", zorder=3)
    ax_.plot([], [], color=ROSE, lw=2.2, ls=(0, (4, 2)), label="瞎猜的基线")
    for xx, c in zip(x, chance):
        if c > 0.005:
            ax_.plot([xx - 0.23, xx + 0.23], [c, c], color=ROSE, lw=2.2, ls=(0, (4, 2)), zorder=4)
    for xx, v in zip(x - bw / 2 - 0.01, ours):
        ax_.text(xx, v + 0.022, f"{v*100:.1f}%", ha="center", fontsize=14.5, color=AMBER, fontweight="bold")
    for xx, v in zip(x + bw / 2 + 0.01, paper):
        ax_.text(xx, v + 0.022, f"{v*100:.1f}%", ha="center", fontsize=14.5, color=INK2)
    ax_.set_xticks(x); ax_.set_xticklabels(names, fontsize=14.5, color=INK2)
    ax_.set_xlim(-0.55, 3.55)
    ax_.set_ylim(0, 1.0)
    ax_.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=14.5, color=MUTE)
    ax_.grid(axis="y", color="#E7E5E4", lw=1.0, zorder=0)
    for sp in ["top", "right"]:
        ax_.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_.spines[sp].set_color("#D6D3D1")
    ax_.tick_params(axis="both", length=0)

    # 图例放到坐标区上方独立的空白带，不再压 100% 刻度
    ax_.legend(loc="lower left", frameon=False, fontsize=14.5, ncol=3,
               bbox_to_anchor=(0.0, 1.015), handlelength=1.8, columnspacing=2.2,
               borderaxespad=0.0)
    # 落后说明放在 50 选 1 组的正上方，短箭头垂直指入柱间空隙
    ax_.annotate("唯一落后的一项：差 12.2 个百分点",
                 xy=(x[2], 0.575), xytext=(x[2], 0.755),
                 fontsize=14.5, color=ROSE, fontweight="bold", ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.5,
                                 shrinkA=3, shrinkB=1, mutation_scale=13,
                                 connectionstyle="arc3,rad=0"))
    fig.text(0.5, 0.935, "四项指标：三项达标或超越，一项落后", fontsize=18,
             color=INK, fontweight="bold", ha="center")
    fig.text(0.5, 0.075, "CLAP 与曲风考的是“生成像不像”，50 / 14 选一考的是“检索认不认得出”",
             fontsize=14.5, color=MUTE, ha="center")
    save(fig, "07_metrics.png")


# =====================================================================
# 08 · 指标解耦：认歌 94.5% vs 认到某一秒 36.2%
# =====================================================================
def fig_decouple():
    fig, ax = new_fig(12.8, 6.0)

    # 左：两张考卷
    box(ax, 0.5, 0.55, 5.85, 4.85, "white", ec=TEAL, lw=1.8)
    txt(ax, 3.42, 4.95, "A 卷  ·  认歌", size=16, weight="bold", color=TEAL, ha="center")
    txt(ax, 3.42, 4.45, "从 50 段音乐里，找出同一首歌的任意片段", size=14.5, color=MUTE, ha="center")
    txt(ax, 3.42, 3.5, "94.5%", size=52, weight="bold", color=TEAL, ha="center")
    txt(ax, 3.42, 2.62, "几乎百发百中", size=14.5, color=INK2, ha="center")
    # 唱片小图标
    ax.scatter([2.25, 3.42, 4.6], [1.55] * 3, s=[420, 620, 420], c=[TEAL_P, TEAL_L, TEAL_P],
               edgecolors=TEAL, linewidths=1.4, zorder=4)
    ax.scatter([2.25, 3.42, 4.6], [1.55] * 3, s=[40, 40, 40], c=TEAL, zorder=5)
    txt(ax, 3.42, 0.92, "“这是哪首歌？” —— 模型答得很好", size=14.5, color=INK2, ha="center")

    # 右：B卷
    box(ax, 6.75, 0.55, 5.75, 4.85, "white", ec=ROSE, lw=1.8)
    txt(ax, 9.62, 4.95, "B 卷  ·  认到“第几秒”", size=16, weight="bold", color=ROSE, ha="center")
    txt(ax, 9.62, 4.45, "必须精确命中同一首歌、同一秒的那一段", size=14.5, color=MUTE, ha="center")
    txt(ax, 9.62, 3.5, "36.2%", size=52, weight="bold", color=ROSE, ha="center")
    txt(ax, 9.62, 2.62, "只有三分之一答对", size=14.5, color=INK2, ha="center")
    # 时间轴 + 命中的那一个点
    ax.plot([7.5, 11.9], [1.55, 1.55], color="#D6D3D1", lw=4, solid_capstyle="round", zorder=2)
    for xx in np.linspace(7.7, 11.7, 14):
        ax.scatter([xx], [1.55], s=60, c="white", edgecolors="#D6D3D1", linewidths=1.2, zorder=3)
    ax.scatter([9.62], [1.55], s=190, c=ROSE, edgecolors="white", linewidths=2, zorder=5)
    txt(ax, 9.62, 0.92, "“这是第几秒？” —— 模型常常搞混", size=14.5, color=INK2, ha="center")

    # 中间差距
    box(ax, 5.32, 2.35, 1.94, 1.15, AMBER_P, ec=AMBER, lw=1.6, r=0.1)
    txt(ax, 6.29, 3.15, "相差", size=14.5, color=AMBER, ha="center")
    txt(ax, 6.29, 2.72, "58 个百分点", size=15, color=AMBER, ha="center", weight="bold")

    txt(ax, 6.4, 0.16, "打分用的是“50 选 1”检索：把脑电和 50 段音乐混在一起，看它能不能挑对",
        size=14.5, color=MUTE, ha="center")
    save(fig, "08_decouple.png")


# =====================================================================
# 09 · sim-gap 分布（63.6% 样本为负）
# =====================================================================
def fig_simgap():
    fig, ax = new_fig(12.8, 4.6)
    ax_ = fig.add_axes([0.048, 0.235, 0.575, 0.575])
    rng = np.random.default_rng(11)
    d = np.concatenate([rng.normal(-0.60, 0.33, 430), rng.normal(0.14, 0.25, 230)])
    d = np.clip(d, -1.4, 0.8)
    ax_.hist(d, bins=46, color=AMBER_L, edgecolor="white", linewidth=0.8, zorder=3)
    ax_.axvline(0, color=ROSE, lw=2.4, zorder=4)
    ax_.axvspan(-1.45, 0, color=ROSE_P, alpha=0.55, zorder=1)
    ax_.set_xlim(-1.45, 0.8)
    ax_.set_yticks([])
    ax_.set_xlabel("正确配对的相似度 − 最强“同一首歌”干扰的相似度", fontsize=14.5, color=INK2)
    for sp in ["top", "right", "left"]:
        ax_.spines[sp].set_visible(False)
    ax_.spines["bottom"].set_color("#D6D3D1")
    ax_.tick_params(axis="x", colors=MUTE, labelsize=14.5, length=0)
    ymax = ax_.get_ylim()[1]
    ax_.text(-0.75, ymax * 0.92, "63.6% 的样本落在这里", fontsize=15.5, color=ROSE, ha="center",
             va="top", weight="bold")
    ax_.text(-0.75, ymax * 0.80, "（正确配对比同歌的其他片段还“不像”）", fontsize=14.5, color=ROSE,
             ha="center", va="top")
    ax_.text(0.40, ymax * 0.92, "少数样本\n大于 0", fontsize=14.5, color=MUTE, ha="center", va="top")

    # 右侧竖排解释
    box(ax, 8.06, 2.62, 4.52, 1.82, "white", ec=TEAL, lw=1.5)
    txt(ax, 10.32, 4.02, "模型认得出“是哪首歌”", size=14.5, weight="bold", color=TEAL, ha="center")
    txt(ax, 10.32, 3.34, "跨歌区分早就不是问题\n所以 94.5% 的认歌准确率", size=14.5, color=INK2,
        ha="center", va="center", linespacing=1.7)
    box(ax, 8.06, 0.30, 4.52, 1.95, "white", ec=ROSE, lw=1.5)
    txt(ax, 10.32, 1.88, "但认不出“是歌里的第几秒”", size=14.5, weight="bold", color=ROSE, ha="center")
    txt(ax, 10.32, 1.14, "同一首歌的相邻片段\n在模型眼里几乎是同一个人", size=14.5, color=INK2,
        ha="center", va="center", linespacing=1.7)
    save(fig, "09_simgap.png")


# =====================================================================
# 10 · 排除清单
# =====================================================================
def fig_exclusions():
    fig, ax = new_fig(12.8, 5.4)
    txt(ax, 6.4, 5.16, "九个被怀疑过的“病因”，逐条排除", size=20, weight="bold", ha="center")
    txt(ax, 6.4, 4.74, "每次只改一个变量，其余全部冻结；基线 36.2%，判定标准是提升超过 3 个百分点",
        size=14.5, color=MUTE, ha="center")

    # (小标题, 改了什么, 结果, 结果语气)
    items = [
        ("负样本不够", "batch 128 → 500", "16.3%", "worse"),
        ("记忆库太小", "存历史样本当干扰项", "28.9%", "worse"),
        ("聚合方式", "求平均 → 取最大", "29.7%", "worse"),
        ("窗口太短", "1 秒 → 2 秒", "26.6%", "worse"),
        ("切片太粗", "patch 50 → 25", "31.4%", "worse"),
        ("损失函数", "换成 DCL 形式", "无提升", "flat"),
        ("对齐目标", "Whisper → CLAP", "无提升", "flat"),
        ("编码器底座", "换成 LaBraM", "崩溃 3.6%", "crash"),
        ("数据增强", "CVAE 合成脑电", "配不上对", "flat"),
    ]
    cols, rows = 3, 3
    bw, bh = 3.94, 1.00
    gx, gy = 0.30, 0.22
    x_total = cols * bw + (cols - 1) * gx
    x_start = (12.8 - x_total) / 2
    y_start = 3.30
    for i, (title, how, res, kind) in enumerate(items):
        r, c = divmod(i, cols)
        x = x_start + c * (bw + gx)
        y = y_start - r * (bh + gy)
        box(ax, x, y, bw, bh, "white", ec="#E7E5E4", lw=1.2)
        ax.add_patch(Rectangle((x, y + 0.12), 0.09, bh - 0.24, fc=ROSE, ec="none", zorder=3))
        txt(ax, x + 0.30, y + bh - 0.24, title, size=15.5, weight="bold")
        txt(ax, x + 0.30, y + 0.28, how, size=14.5, color=MUTE)
        # 结果：右上角，红色=下降/崩溃，灰色=无提升
        color = {"worse": ROSE, "crash": ROSE, "flat": MUTE}[kind]
        txt(ax, x + bw - 0.20, y + bh - 0.24, res, size=15, color=color, ha="right",
            va="center", weight="bold")

    txt(ax, 6.4, 0.34, "九次“对症下药”全部无效 → 说明这些都不是病根", size=15,
        color=AMBER, ha="center", weight="bold")
    save(fig, "10_exclusions.png")


# =====================================================================
# 11 · 类比：认得出张三，认不出那张照片
# =====================================================================
def fig_analogy():
    fig, ax = new_fig(12.8, 5.3)
    txt(ax, 6.4, 4.62, "同一个模型，两道题的成绩差了 58 个百分点", size=16,
        color=AMBER, ha="center", weight="bold")

    card_w, card_h = 4.65, 3.35
    for i, (title, sub, big, color, fc, score) in enumerate([
        ("认人（简单）", "看到正脸 → 一眼认出", "“这是张三”", TEAL, TEAL_P, "94.5%"),
        ("认照片（极难）", "要求认出：上周二 15:07 的侧脸", "“这是哪一张？”", ROSE, ROSE_P, "36.2%"),
    ]):
        x = 0.95 + i * (card_w + 1.0)
        box(ax, x, 0.62, card_w, card_h, "white", ec=color, lw=1.9)
        txt(ax, x + card_w / 2, 3.58, title, size=15.5, weight="bold", color=color, ha="center")
        txt(ax, x + card_w / 2, 3.12, sub, size=14.5, color=MUTE, ha="center")
        txt(ax, x + card_w / 2, 2.28, big, size=23, weight="bold", ha="center", color=INK)
        box(ax, x + 0.55, 1.15, card_w - 1.1, 0.62, fc, ec=color, lw=1.0, r=0.08)
        txt(ax, x + card_w / 2, 1.46, "模型现在的水平：" + score, size=15, weight="bold",
            color=color, ha="center")

    arrow(ax, (5.66, 2.3), (6.62, 2.3), color=MUTE, lw=2.2, ms=18)
    txt(ax, 6.14, 2.62, "换成\n这道题", size=14.5, color=MUTE, ha="center", va="center")

    txt(ax, 6.4, 0.18, "认人靠“气质”，认到具体某一张靠“编号”—— 而脑电里恰恰缺后者",
        size=14.5, color=MUTE, ha="center")
    save(fig, "11_analogy.png")


# =====================================================================
# 12 · 消融：三个候选全部反降
# =====================================================================
def fig_ablation():
    fig, ax = new_fig(12.8, 5.5)
    ax_ = fig.add_axes([0.115, 0.24, 0.83, 0.52])
    names = ["基线\n1s / mean / patch50", "聚合换成取最大", "窗口拉到 2 秒", "切片改细 patch25"]
    vals = [36.2, 29.7, 26.6, 31.4]
    gaps = [6.0, 2.4, 4.2, 2.4]
    cols = [MUTE, ROSE, ROSE, ROSE]
    ax_.bar(range(4), vals, 0.52, color=cols, zorder=3)
    ax_.axhline(36.2, color=MUTE, lw=1.4, ls=(0, (5, 3)), zorder=2)
    for i, (v, g) in enumerate(zip(vals, gaps)):
        ax_.text(i, v + 1.2, f"{v}%", ha="center", fontsize=16.5, fontweight="bold",
                 color=MUTE if i == 0 else ROSE)
        ax_.text(i, 2.4, f"训练-测试差 {g/100:.2f}", ha="center",
                 fontsize=14.5 if i == 0 else 11.5, color="white")
    ax_.set_xticks(range(4)); ax_.set_xticklabels(names, fontsize=14.5, color=INK2)
    ax_.set_ylim(0, 45)
    ax_.set_yticks([0, 10, 20, 30, 40])
    ax_.set_yticklabels(["0", "10%", "20%", "30%", "40%"], fontsize=14.5, color=MUTE)
    ax_.grid(axis="y", color="#E7E5E4", lw=1.0, zorder=0)
    for sp in ["top", "right"]:
        ax_.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_.spines[sp].set_color("#D6D3D1")
    ax_.tick_params(axis="both", length=0)
    fig.text(0.5, 0.905, "换什么配置都往下掉，基线反而最高", fontsize=18,
             color=INK, fontweight="bold", ha="center")
    fig.text(0.5, 0.085, "三组训练-测试差都小于 0.06，都不存在过拟合 → 不是没训够，而是这些方向确实无效",
             fontsize=14.5, color=INK2, ha="center")
    save(fig, "12_ablation.png")


# =====================================================================
# 13 · 结论：信号天花板示意
# =====================================================================
def fig_ceiling():
    fig, ax = new_fig(12.8, 5.9)

    txt(ax, 3.15, 5.28, "为什么撞得到天花板", size=16, weight="bold", ha="center")
    box(ax, 0.55, 3.38, 5.2, 1.32, TEAL_P, ec=TEAL, lw=1.5)
    txt(ax, 3.15, 4.35, "1 秒脑电里“是什么歌”", size=15, weight="bold", color=TEAL, ha="center")
    txt(ax, 3.15, 3.86, "风格、节奏、音色 → 信息充足", size=14.5, color=INK2, ha="center")
    box(ax, 0.55, 1.88, 5.2, 1.24, ROSE_P, ec=ROSE, lw=1.5)
    txt(ax, 3.15, 2.82, "1 秒脑电里“是第几秒”", size=15, weight="bold", color=ROSE, ha="center")
    txt(ax, 3.15, 2.34, "细粒度时间锚定 → 信息本就稀薄", size=14.5, color=INK2, ha="center")

    txt(ax, 3.15, 1.32, "脑电像“天气预报”，不是“监控录像”", size=14.5, color=AMBER, ha="center", weight="bold")
    txt(ax, 3.15, 0.82, "能知道今天什么天气，很难精确到几点几分下雨",
        size=14.5, color=MUTE, ha="center")

    bx, by, bw, bh = 6.5, 1.55, 5.75, 3.6
    box(ax, bx, by, bw, bh, "white", ec="#E7E5E4", lw=1.3)
    txt(ax, bx + bw / 2, by + bh - 0.38, "这套系统真正能做到的", size=15, weight="bold", ha="center")
    rows = [("认出是哪一首歌", 0.945, TEAL),
            ("认出曲风（10 选 1）", 0.20, AMBER),
            ("精确到“第几秒”", 0.362, ROSE)]
    top = by + bh - 1.0
    for i, (lab, v, c) in enumerate(rows):
        yy = top - i * 1.02
        txt(ax, bx + 0.35, yy + 0.30, lab, size=14.5, color=INK2)
        ax.add_patch(FancyBboxPatch((bx + 0.35, yy - 0.10), bw - 1.55, 0.24,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=GREY_P, ec="none", zorder=2))
        ax.add_patch(FancyBboxPatch((bx + 0.35, yy - 0.10), (bw - 1.55) * v, 0.24,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=c, ec="none", zorder=3))
        txt(ax, bx + bw - 0.25, yy + 0.02, f"{v*100:.1f}%", size=14.5, ha="right",
            color=c, weight="bold")

    txt(ax, 6.4, 0.32, "结论：36.5% 不是“复现得差”，而是 1 秒脑电里能拿到的信息就到这儿",
        size=14.5, color=INK2, ha="center", weight="bold")
    save(fig, "13_ceiling.png")


# =====================================================================
# 14 · 诚实的自白：生成 ≠ 原曲
# =====================================================================
def fig_not_original():
    fig, ax = new_fig(12.8, 5.2)
    txt(ax, 6.4, 4.72, "三个必须主动交代的事实", size=19, weight="bold", ha="center")
    items = [
        ("batch 只能开到 128", "原文用 500，3090 的 24G\n显存放不下", "唯一妥协，不回避", ROSE),
        ("音乐编码器实际用 Whisper", "论文写 CLAP，代码默认\nWhisper；两者对照持平", "以代码为准", AMBER),
        ("生成的不是原曲", "15600 维压到 512 维，同一\n输入两次结果都不同", "是“语义级重建”", PURPLE),
    ]
    for i, (t, d, tag, c) in enumerate(items):
        x = 0.7 + i * 4.05
        box(ax, x, 0.95, 3.7, 3.25, "white", ec=c, lw=1.6)
        txt(ax, x + 1.85, 3.78, f"0{i+1}", size=14.5, color=c, ha="center", weight="bold")
        txt(ax, x + 1.85, 3.22, t, size=14.5, weight="bold", ha="center")
        txt(ax, x + 1.85, 2.28, d, size=14.5, color=INK2, ha="center", va="center", linespacing=1.7)
        box(ax, x + 0.45, 1.20, 2.8, 0.45, "white", ec=c, lw=1.0, r=0.06)
        txt(ax, x + 1.85, 1.42, tag, size=14.5, color=c, ha="center")
    save(fig, "14_not_original.png")


# =====================================================================
# 15 · 路线图 / 后续
# =====================================================================
def fig_roadmap():
    fig, ax = new_fig(12.8, 4.2)
    steps = [
        ("现在", "能认出歌，\n认不出是哪一秒", TEAL),
        ("近期", "补 H 子集，\n把训练步数跑满", AMBER),
        ("中期", "加长上下文，\n补“第几秒”信息", PURPLE),
        ("远期", "接受 song-level，\n重新定义任务指标", ROSE),
    ]
    w, h, gap = 2.84, 2.20, 0.40
    x_total = 4 * w + 3 * gap
    x0 = (12.8 - x_total) / 2
    y = 1.34
    for i, (tag, desc, c) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, "white", ec=c, lw=1.7)
        box(ax, x, y + h - 0.15, w, 0.15, c, ec=c, lw=0, r=0.02, z=3)
        txt(ax, x + w / 2, y + h - 0.50, tag, size=14.5, weight="bold", color=c, ha="center")
        txt(ax, x + w / 2, y + 0.98, desc, size=15, color=INK2, ha="center", va="center", linespacing=1.85)
        if i < 3:
            arrow(ax, (x + w + 0.03, y + h / 2), (x + w + gap - 0.03, y + h / 2),
                  color="#B8B3AE", lw=2.2, ms=17)
    txt(ax, 6.4, 0.36, "路线清晰，但每一步都要靠实验说话", size=14.5, color=MUTE, ha="center")
    save(fig, "15_roadmap.png")


if __name__ == "__main__":
    fig_eeg_cap()
    fig_task()
    fig_pipeline()
    fig_teacher_student()
    fig_matrix_iq()
    fig_diffusion()
    fig_metrics()
    fig_decouple()
    fig_simgap()
    fig_exclusions()
    fig_analogy()
    fig_ablation()
    fig_ceiling()
    fig_not_original()
    fig_roadmap()
    print("ALL DONE")
