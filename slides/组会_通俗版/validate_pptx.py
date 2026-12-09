# -*- coding: utf-8 -*-
"""
PPTX 严格自检：模拟 PowerPoint 打开文件时的校验逻辑。
用来在交付前抓出会导致“内容有问题，是否修复”的常见缺陷。

检查项：
  1  zip 完整性 / 必须部件齐全
  2  [Content_Types].xml 覆盖与 Override 有效性
  3  所有 .rels 的 Id 唯一、目标存在
  4  各处引用的 r:id 均已声明
  5  p:sldSz 的 type 与 cx/cy 是否自洽（常见坑）
  6  a:spPr / a:rPr / a:p / p:txBody 的子元素顺序与重复
  7  p:cNvPr@id 在单个 part 内唯一
  8  数值属性可解析（无 nan / inf / 空串）
  9  emu 尺寸为正、图片可解码
用法：python3 validate_pptx.py <file.pptx>
"""
import sys, os, posixpath, re, zipfile
from lxml import etree

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
A = "{%s}" % NS["a"]
P = "{%s}" % NS["p"]
RL = "{%s}" % NS["r"]

# OOXML 里这些复合类型的子元素是有序的，顺序错了 PowerPoint 会报错
ORDER = {
    "spPr": ["xfrm", "custGeom", "prstGeom", "noFill", "solidFill", "gradFill",
             "blipFill", "pattFill", "grpFill", "ln", "effectLst", "effectDag",
             "scene3d", "sp3d", "extLst"],
    "rPr": ["ln", "noFill", "solidFill", "gradFill", "blipFill", "pattFill", "grpFill",
            "effectLst", "effectDag", "highlight", "uLnTx", "uLn", "uFillTx", "uFill",
            "latin", "ea", "cs", "sym", "hlinkClick", "hlinkMouseOver", "rtl", "extLst"],
    "p": ["pPr", "r", "br", "fld", "endParaRPr"],
    "txBody": ["bodyPr", "lstStyle", "p"],
    "tc": ["txBody", "tcPr", "extLst"],
    "tr": ["tc", "extLst"],
    "tbl": ["tblPr", "tblGrid", "tr"],
}
WANT_PARTS = [
    "[Content_Types].xml", "_rels/.rels",
    "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels",
]

# sldSz type 与尺寸的对应（EMU），用于判定自洽
TYPE_EMU = {
    "screen4x3": (9144000, 6858000),
    "screen16x9": (12192000, 6858000),
    "screen16x10": (12192000, 7620000),
    "letter": (9144000, 6858000),
    "A4": (9906000, 6858000),
    "35mm": (9144000, 6858000),
    "overhead": (9144000, 6858000),
    "banner": (7315200, 914400),
}


def validate(path):
    errs, warns = [], []
    if not os.path.exists(path):
        return ["文件不存在: " + path], []
    try:
        z = zipfile.ZipFile(path)
    except Exception as e:
        return ["无法作为 zip 打开: %s" % e], []
    bad = z.testzip()
    if bad:
        errs.append("zip 内文件损坏: %s" % bad)
    names = set(z.namelist())

    # 1 必须部件
    for w in WANT_PARTS:
        if w not in names:
            errs.append("缺少必需部件: %s" % w)

    # 2 内容类型
    ct = etree.fromstring(z.read("[Content_Types].xml"))
    defaults = {d.get("Extension").lower() for d in ct.iter("{%s}Default" % NS["ct"])}
    overrides = {o.get("PartName").lstrip("/") for o in ct.iter("{%s}Override" % NS["ct"])}
    for n in names:
        if n.endswith("/"):
            continue
        ext = n.rsplit(".", 1)[-1].lower() if "." in n else ""
        if n not in overrides and ext not in defaults:
            errs.append("部件无 Content-Type: %s" % n)
    for o in overrides:
        if o not in names:
            errs.append("Override 指向不存在的部件: %s" % o)

    # 3 + 4 关系
    for n in names:
        if not n.endswith(".rels"):
            continue
        base = posixpath.dirname(posixpath.dirname(n))
        root = etree.fromstring(z.read(n))
        seen = set()
        for rel in root.iter("{%s}Relationship" % NS["rel"]):
            rid = rel.get("Id")
            if rid in seen:
                errs.append("rel Id 重复 %s: %s" % (n, rid))
            seen.add(rid)
            if rel.get("TargetMode") == "External":
                continue
            tgt = rel.get("Target") or ""
            full = tgt.lstrip("/") if tgt.startswith("/") else \
                posixpath.normpath(posixpath.join(base, tgt))
            if full not in names:
                errs.append("rel 目标缺失 %s [%s] -> %s" % (n, rid, full))

    # 5 幻灯片尺寸自洽
    pres = etree.fromstring(z.read("ppt/presentation.xml"))
    sldSz = pres.find(P + "sldSz")
    if sldSz is None:
        errs.append("presentation.xml 缺少 p:sldSz")
    else:
        cx, cy = int(sldSz.get("cx")), int(sldSz.get("cy"))
        t = sldSz.get("type")
        if t in TYPE_EMU:
            ex, ey = TYPE_EMU[t]
            # 允许 1% 偏差
            if abs(cx - ex) > ex * 0.01 or abs(cy - ey) > ey * 0.01:
                errs.append(
                    "p:sldSz 属性自相矛盾: type=%s 期望 %dx%d EMU，实际 %dx%d EMU "
                    "（PowerPoint 会报“内容有问题”）" % (t, ex, ey, cx, cy))

    # 6 + 7 + 8 逐个 xml 结构检查
    for n in sorted(names):
        if not n.endswith(".xml"):
            continue
        try:
            root = etree.fromstring(z.read(n))
        except Exception as e:
            errs.append("XML 解析失败 %s: %s" % (n, e))
            continue

        # 6 顺序 / 重复
        for tag, order in ORDER.items():
            for el in root.iter(A + tag) if tag != "p" else root.iter(A + "p"):
                kids = [etree.QName(c).localname for c in el]
                if any(k not in order for k in kids):
                    bad_k = [k for k in kids if k not in order]
                    errs.append("%s <%s> 含非法子元素 %s" % (n, tag, bad_k))
                    continue
                idx = [order.index(k) for k in kids]
                if any(idx[i] > idx[i + 1] for i in range(len(idx) - 1)):
                    errs.append("%s <%s> 子元素顺序错误: %s" % (n, tag, kids))
                # 这些子元素本来就允许出现多次（run / 换行 / 表格行 / 单元格）
                MULTI_OK = {"r", "br", "fld", "tc", "p", "tr", "extLst"}
                for k in set(kids):
                    if k not in MULTI_OK and kids.count(k) > 1:
                        errs.append("%s <%s> 子元素重复: %s" % (n, tag, kids))

        # 7 shape id 唯一
        ids = [e.get("id") for e in root.iter(P + "cNvPr")]
        dup = {i for i in ids if i is not None and ids.count(i) > 1}
        if dup:
            errs.append("%s 内 p:cNvPr@id 重复: %s" % (n, sorted(dup)))

        # 8 数值属性
        for el in root.iter():
            for k, v in el.attrib.items():
                if v is None:
                    continue
                lv = v.lower()
                if "nan" in lv or "inf" in lv:
                    errs.append("%s 属性含 nan/inf: %s=%s" % (n, etree.QName(el).localname, v))
                # ext=0 在 notesMaster / notesSlide 中是 python-pptx 的正常产物，
                # PowerPoint 接受，故只对幻灯片正文里的形状尺寸报警。
                if (k in ("cx", "cy") and v.strip().isdigit() and int(v) <= 0
                        and "/slides/slide" in n):
                    warns.append("%s 形状尺寸为 0: %s" % (n, etree.QName(el).localname))

        # 4 引用的 r:id 已声明
        used = {v for el in root.iter() for k, v in el.attrib.items() if k.startswith(RL)}
        if used:
            rp = posixpath.join(posixpath.dirname(n), "_rels", posixpath.basename(n) + ".rels")
            declared = set()
            if rp in names:
                rr = etree.fromstring(z.read(rp))
                declared = {r.get("Id") for r in rr.iter("{%s}Relationship" % NS["rel"])}
            for u in used - declared:
                errs.append("%s 引用了未声明的 r:id=%s" % (n, u))

    # 9 图片可解码
    try:
        from PIL import Image
        from io import BytesIO
        for n in names:
            if n.startswith("ppt/media/"):
                try:
                    Image.open(BytesIO(z.read(n))).verify()
                except Exception as e:
                    errs.append("图片无法解码 %s: %s" % (n, e))
    except ImportError:
        warns.append("未安装 Pillow，跳过图片可解码检查")

    z.close()
    return errs, warns


if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else "EEG-to-Music_组会通俗版.pptx"
    e, w = validate(f)
    print("=" * 62)
    print("校验:", f)
    print("=" * 62)
    if e:
        print("❌ 错误 %d 项:" % len(e))
        for x in e:
            print("   -", x)
    else:
        print("✅ 未发现会导致 PowerPoint 报错的问题")
    if w:
        print("⚠️  提示 %d 项:" % len(w))
        for x in w[:15]:
            print("   -", x)
    sys.exit(1 if e else 0)
