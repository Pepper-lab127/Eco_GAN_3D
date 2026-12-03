"""Sheet 13 - Lockport water stages: the site at 1:500 in the manner of
Fisk's 1944 Mississippi meander-belt plates, drawn in the style of the
site-model map (sheet 11).

Instead of the river's past courses, its recorded water stages, layered:

  - STAGE BANDS: translucent colour between successive stages, each from the
    records - below the dam: winter low, summer, the median spring high, the
    1-in-10 high and the 1997 crest (05OJ010 flow through its stage-flow fit);
    above the dam: the winter pool, the spring-summer pool, the autumn pool
    (curtains down), the 2009 flood and the 1997 crest (05OJ021 levels); the
    floodway: spilling over its outlet crest, and running deep (estimated)
  - YEAR LINES: each year's highest water's edge, coloured by decade (above
    the dam 1996-2025, measured; below the dam 1963-2007, from flow)
  - stage edges as dashed bank lines, stage numbers in circles, a legend
    table

Each stage's extent is a bathtub fill from the river through ground lower
than the level (the dam and the floodway channel held apart), on the 1 m
lidar ground.

    python -m sheets.water_stages [--px 0.25]
"""

import argparse
import base64
import io
import json
import math
import os

import contourpy
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import box, shape
from shapely.ops import transform as shp_transform, unary_union

from drawing import hydrometric, terrain
from drawing.svg import Svg, points_to_path
from sheets.model_print import ROAD_W, ortho

INK = "#111111"
DECADE = {1960: "#c0392b", 1970: "#e67e22", 1980: "#d4ac0d", 1990: "#27ae60", 2000: "#2e86c1", 2010: "#8e44ad",
          2020: "#c2185b"}
# Greyscale version: each stage a grey and a pattern, each decade a grey and a dash.
GREY_STAGE = {"2": ("#e4e4e4", None), "3": ("#cbcbcb", "dots"), "4": ("#a8a8a8", "lnA"), "5": ("#7c7c7c", "cross"),
              "B": ("#dfdfdf", None), "C": ("#bebebe", "lnH"), "D": ("#9d9d9d", "lnB"), "E": ("#737373", "cross"),
              "G": ("#d3d3d3", "dots"), "H": ("#a2a2a2", "lnW")}
# Matte version, after the Fisk (1944) plates: chalky earth and pastel tones on cream paper.
MATTE_STAGE = {"2": ("#c9d4b4", None), "3": ("#a9b98a", None), "4": ("#d8ae9c", "mtA"), "5": ("#b8705f", "mtX"),
               "B": ("#bccbd2", None), "C": ("#8fa9b8", "mtB"), "D": ("#dcc38c", None), "E": ("#c58f62", "mtA"),
               "G": ("#e3cfa8", "mtD"), "H": ("#bf9a72", "mtW")}
MATTE_DECADE = {1960: "#a3574a", 1970: "#c08452", 1980: "#b59c4f", 1990: "#7f9466", 2000: "#6d8ea3", 2010: "#8a7499",
                2020: "#a86a7e"}
MATTE_INK = "#5a4a3f"
GREY_DECADE = {1960: ("#111111", "none"), 1970: ("#3a3a3a", "3 0.8"), 1980: ("#555555", "0.9 0.7"),
               1990: ("#222222", "4 0.8 0.8 0.8"), 2000: ("#6a6a6a", "none"), 2010: ("#444444", "2 1.4"),
               2020: ("#000000", "6 1")}


def thresholds(floodable, water, levels):
    """Lowest level (m) at which each cell is reached from `water`; inf if never."""
    thr = np.full(floodable.shape, np.inf)
    thr[water] = -np.inf
    for lv in levels:
        wet = terrain.flood(floodable, lv, water)
        new = wet & np.isinf(thr) & (thr > 0)
        thr[new] = lv
    return thr


def build(a):
    rng = np.random.default_rng(13)
    Wp, Hp = a.sheet
    svg = Svg(Wp, Hp)
    L = dict(grid="GRID", ortho="ORTHO · STYLISED FROM LIDAR (RASTER)", veil="VEIL · WHITE",
             ctx="ELEVATION LINES · EVERY 1.5 M", bands="STAGE BANDS · TRANSLUCENT", hatch="STAGE BANDS · HATCH",
             years="YEAR RIBBONS · EACH YEAR'S HIGH WATER, BY DECADE", edges="STAGE EDGES · DASHED BANK LINES",
             roads="ROADS · WHITE", blds="BUILDINGS · FILLED", struct="STRUCTURES", nums="STAGE NUMBERS",
             legend="LEGEND", frame="FRAME", north="NORTH ARROW", scale="SCALE BAR", text="TEXT")
    for v in L.values():
        svg.layer(v)
    mm = 1000.0 / a.scale
    r0, r1, c0, c1 = a.window
    W, H = (c1 - c0) * mm, (r1 - r0) * mm
    ox, oy = (Wp - W) / 2, a.top
    # Hatch patterns.
    for pid, ang, gap, col in (("hatchA", 45, 1.6, "#9a2f2f"), ("hatchB", -45, 1.6, "#2f5f8f"), ("hatchC", 45, 2.2, "#8a5a2a")):
        svg.defs.append(f'<pattern id="{pid}" patternUnits="userSpaceOnUse" width="{gap}" height="{gap}" '
                        f'patternTransform="rotate({ang})"><line x1="0" y1="0" x2="0" y2="{gap}" stroke="{col}" '
                        f'stroke-width="0.25"/></pattern>')
    gi = "#2a2a2a"
    for pid, ang, gap, sw in (("lnA", 45, 1.4, 0.2), ("lnB", -45, 1.4, 0.2), ("lnH", 0, 1.2, 0.15), ("lnW", 45, 2.4, 0.2)):
        rot = 90 - ang
        svg.defs.append(f'<pattern id="{pid}" patternUnits="userSpaceOnUse" width="{gap}" height="{gap}" '
                        f'patternTransform="rotate({rot})"><line x1="0" y1="0" x2="0" y2="{gap}" stroke="{gi}" '
                        f'stroke-width="{sw}"/></pattern>')
    for pid, ang, gap, sw in (("mtA", 45, 1.5, 0.22), ("mtB", -45, 1.5, 0.22), ("mtW", 45, 2.6, 0.22)):
        svg.defs.append(f'<pattern id="{pid}" patternUnits="userSpaceOnUse" width="{gap}" height="{gap}" '
                        f'patternTransform="rotate({90 - ang})"><line x1="0" y1="0" x2="0" y2="{gap}" stroke="{MATTE_INK}" '
                        f'stroke-width="{sw}"/></pattern>')
    svg.defs.append(f'<pattern id="mtX" patternUnits="userSpaceOnUse" width="1.5" height="1.5" '
                    f'patternTransform="rotate(45)"><path d="M0,0V1.5M0,0H1.5" stroke="{MATTE_INK}" stroke-width="0.2"/></pattern>')
    svg.defs.append(f'<pattern id="mtD" patternUnits="userSpaceOnUse" width="1.6" height="1.4">'
                    f'<circle cx="0.4" cy="0.35" r="0.16" fill="{MATTE_INK}"/><circle cx="1.2" cy="1.05" r="0.16" fill="{MATTE_INK}"/></pattern>')
    svg.defs.append(f'<pattern id="cross" patternUnits="userSpaceOnUse" width="1.4" height="1.4" '
                    f'patternTransform="rotate(45)"><path d="M0,0V1.4M0,0H1.4" stroke="{gi}" stroke-width="0.2"/></pattern>')
    svg.defs.append(f'<pattern id="dots" patternUnits="userSpaceOnUse" width="1.5" height="1.3">'
                    f'<circle cx="0.4" cy="0.35" r="0.17" fill="{gi}"/><circle cx="1.15" cy="1.0" r="0.17" fill="{gi}"/></pattern>')
    # Grid.
    svg.layer(L["grid"])
    dmi, dma = [], []
    for x in np.arange(0, Wp + 0.1, a.grid):
        (dma if round(x / a.grid) % 5 == 0 else dmi).append(f"M{x:.1f},0V{Hp:.1f}")
    for y in np.arange(0, Hp + 0.1, a.grid):
        (dma if round(y / a.grid) % 5 == 0 else dmi).append(f"M0,{y:.1f}H{Wp:.1f}")
    svg.path("".join(dmi), fill="none", stroke="#c8c8c8", stroke_width=0.05, opacity=0.6)
    svg.path("".join(dma), fill="none", stroke="#a5a5a5", stroke_width=0.1, opacity=0.6)

    src = rasterio.open(a.dtm)
    dtm = src.read(1).astype(float)
    dtm[dtm < -1000] = np.nan
    dsm = rasterio.open(a.dsm).read(1).astype(float)
    dsm[dsm < -1000] = np.nan
    left, top = src.transform.c, src.transform.f
    fwd = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    clip = svg.clip_rect(ox, oy, W, H)
    frame = box(ox, oy, ox + W, oy + H)

    def to_map(g):
        return shp_transform(lambda lon, lat, z=None: (
            ox + (np.asarray(fwd.transform(lon, lat)[0]) - left - c0) * mm,
            oy + (top - np.asarray(fwd.transform(lon, lat)[1]) - r0) * mm), g)

    img, _ = ortho(dtm, dsm, (r0, r1, c0, c1), a.px, a.water_max, rng)
    if a.grey or a.matte:
        img = np.asarray(Image.fromarray(img).convert("L").convert("RGB"))
    svg.layer(L["ortho"])
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=a.jpeg_q)
    svg.image(ox, oy, W, H, "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), opacity=0.9)
    svg.layer(L["veil"])
    svg.rect(ox, oy, W, H, fill="#f7f7f7" if a.grey else "#fbf8f1", stroke="none", opacity=a.veil)

    # ---------------------------------------------------------------- stages
    g = np.nan_to_num(dtm[r0:r1, c0:c1], nan=np.nanmax(dtm[r0:r1, c0:c1]))
    gs = ndimage.gaussian_filter(g, 1.0)
    dam = a.dam_row - r0
    _, w_up, w_dn = terrain.river_reaches(gs, dam, 223.2, min_cells=600, keep_near=20)
    barrier = np.zeros(gs.shape, bool)
    barrier[dam - 2:dam + 3, a.dam_cols[0] - c0:a.dam_cols[1] - c0] = True
    reg = np.load(a.regimes)
    cls = np.kron(reg["cls"], np.ones((int(reg["st"]), int(reg["st"])), np.int8))[:gs.shape[0], :gs.shape[1]]
    channel = cls == 5
    up_m = np.broadcast_to(np.arange(gs.shape[0])[:, None] > dam, gs.shape)
    floodable = np.where(barrier | channel, np.inf, gs)
    levels = np.arange(217.2, 226.01, 0.05)
    thr_up = np.where(up_m, thresholds(np.where(up_m, floodable, np.inf), w_up, levels), np.inf)
    thr_dn = np.where(~up_m, thresholds(np.where(~up_m, floodable, np.inf), w_dn, levels), np.inf)
    corridor = ndimage.binary_dilation(channel, iterations=60)
    river_side = np.isfinite(thr_dn) & (thr_dn <= 223.1) & ~channel
    fw_floodable = np.where(corridor & ~barrier & ~river_side, gs, np.inf)
    thr_fw = thresholds(fw_floodable, channel & (gs <= np.nanpercentile(gs[channel], 20)), np.arange(218.0, 226.01, 0.05))
    thr_fw = np.where(np.isfinite(thr_up) | (np.isfinite(thr_dn) & (thr_dn < thr_fw)), np.inf, thr_fw)

    # Levels from the records.
    du, lu, _ = hydrometric.load_wsc_daily(a.level_csv, "level")
    up = {d: v for d, v in zip(du, lu) if v == v}
    dq, q, sq = hydrometric.load_wsc_daily(a.flow_csv, "discharge")
    dh, hh, _ = hydrometric.load_wsc_daily(a.flow_csv, "level")
    rating, rmse, _ = hydrometric.fit_rating(dq, q, sq, dh, hh)
    dn_level = [v for v in hh if v == v]
    month_med = lambda mths: float(np.median([v for d, v in up.items() if d.month in mths]))
    ann_q = {}
    for d, v, s in zip(dq, q, sq):
        if v == v and s != "B" and 1963 <= d.year <= 2007:
            ann_q[d.year] = max(ann_q.get(d.year, 0), v)
    amax = np.array(sorted(ann_q.values()))
    dlv = pd_month_median = None
    below = [  # (num, name, level, colour, hatch)
        ("1", "WINTER LOW, BELOW THE DAM", float(np.percentile(dn_level, 10)), None, None),
        ("2", "SUMMER, BELOW THE DAM", float(np.median(dn_level)), "#a9cfc0", None),
        ("3", "MEDIAN SPRING HIGH", float(rating(np.percentile(amax, 50))), "#b8d77a", None),
        ("4", "1-IN-10 SPRING HIGH", float(rating(np.percentile(amax, 90))), "#f29aa6", None),
        ("5", "1997 CREST (EST., ±0.4 M)", float(rating(4320)), "#d9473f", "hatchA"),
    ]
    above = [
        ("A", "WINTER POOL (MAR)", month_med((3,)), None, None),
        ("B", "SPRING-SUMMER POOL (MAY-JUL)", month_med((5, 6, 7)), "#8ec5e6", None),
        ("C", "AUTUMN POOL, CURTAINS DOWN (AUG-OCT)", float(np.percentile([v for d, v in up.items() if d.month in (8, 9, 10)], 90)),
         "#5aa3d0", "hatchB"),
        ("D", "2009 FLOOD", max(v for d, v in up.items() if d.year == 2009), "#f6c55a", None),
        ("E", "1997 CREST", max(v for d, v in up.items() if d.year == 1997), "#e8743b", "hatchA"),
    ]
    fw = [("F", "FLOODWAY BED", float(np.nanpercentile(gs[channel], 20)) + 0.1, None, None),
          ("G", "FLOODWAY SPILLING OVER ITS OUTLET CREST", 223.3, "#f0b766", None),
          ("H", "FLOODWAY RUNNING DEEP (EST.)", 225.0, "#d6893f", "hatchC")]
    if a.grey or a.matte:
        pal = GREY_STAGE if a.grey else MATTE_STAGE
        below, above, fw = ([(n, nm, lv, *pal.get(n, (None, None))) for n, nm, lv, _, _ in st] for st in (below, above, fw))
    for row in below + above + fw:
        print(f"{row[0]} {row[1]:42s} {row[2]:.2f}")

    def path_of(mask_poly_pts):
        return mask_poly_pts

    def bands(thr, stages, op):
        th = np.where(np.isfinite(thr), thr, 999.0)
        th = np.where(np.isneginf(thr), 0.0, th)
        gen = contourpy.contour_generator(z=th, fill_type=contourpy.FillType.OuterOffset)
        lgen = contourpy.contour_generator(z=th)
        out = []
        for (n0, _, l0, _, _), (n1, name, l1, col, hatch) in zip(stages[:-1], stages[1:]):
            pts_l, offs_l = gen.filled(l0 + 1e-3, l1 + 1e-3)
            dd = ""
            for pts, offs in zip(pts_l, offs_l):
                for i in range(len(offs) - 1):
                    ring = pts[offs[i]:offs[i + 1]]
                    dd += points_to_path(ox + (ring[:, 0] + 0.5) * mm, oy + (ring[:, 1] + 0.5) * mm) + "Z"
            if dd:
                svg.layer(L["bands"])
                svg.open_group(clip_path=clip)
                svg.path(dd, fill=col, stroke="none", fill_rule="evenodd", opacity=op)
                svg.close_group()
                if hatch:
                    svg.layer(L["hatch"])
                    svg.open_group(clip_path=clip)
                    svg.path(dd, fill=f"url(#{hatch})", stroke="none", fill_rule="evenodd", opacity=0.8)
                    svg.close_group()
            out.append((n1, l0, l1))
        # Stage edges as dashed bank lines; numbers in circles on each edge's longest stretch.
        for i, (num, name, lv, col, hatch) in enumerate(stages):
            lines = [ln for ln in lgen.lines(lv + 1e-3) if len(ln) > 60]
            if not lines:
                continue
            if i > 0:  # the river's own edge (lowest stage) gets no line: the bands show it
                svg.layer(L["edges"])
                svg.open_group(clip_path=clip)
                svg.path("".join(points_to_path(ox + (ln[:, 0] + 0.5) * mm, oy + (ln[:, 1] + 0.5) * mm) for ln in lines),
                         fill="none", stroke=INK, stroke_width=0.35 if i == len(stages) - 1 else 0.2,
                         stroke_dasharray="4 1 0.6 1" if i == len(stages) - 1 else "2.5 1")
                svg.close_group()
            svg.layer(L["nums"])
            for ln in sorted(lines, key=len, reverse=True)[:2]:
                for frac in (0.3, 0.75):
                    p = ln[int(len(ln) * frac)]
                    x, y = ox + (p[0] + 0.5) * mm, oy + (p[1] + 0.5) * mm
                    if ox + 4 < x < ox + W - 4 and oy + 4 < y < oy + H - 4:
                        svg.circle(x, y, 2.6, fill="#ffffff", stroke=INK, stroke_width=0.25)
                        svg.text(x, y + 0.9, num, size=2.4, fill=INK, anchor="middle", weight="bold")
        return out

    bands(thr_dn, below, 0.75 if a.matte else 0.55)
    bands(thr_up, above, 0.75 if a.matte else 0.55)
    bands(thr_fw, fw, 0.75 if a.matte else 0.55)

    # Year lines: each year's highest water's edge, by decade.
    svg.layer(L["years"])
    svg.open_group(clip_path=clip)
    yrs_dn = {y: float(rating(v)) for y, v in ann_q.items()}
    yrs_up = {}
    for d, v in up.items():
        yrs_up[d.year] = max(yrs_up.get(d.year, -1), v)
    for thr, yrs in ((thr_dn, yrs_dn), (thr_up, yrs_up)):
        th = np.where(np.isfinite(thr), thr, 999.0)
        th = np.where(np.isneginf(thr), 0.0, th)
        lgen = contourpy.contour_generator(z=ndimage.gaussian_filter(th, 0.6))
        fgen = contourpy.contour_generator(z=ndimage.gaussian_filter(th, 0.6), fill_type=contourpy.FillType.OuterOffset)
        for y, lv in sorted(yrs.items()):
            col = DECADE[(y // 10) * 10]
            dash = "none"
            if a.grey:
                col, dash = GREY_DECADE[(y // 10) * 10]
            elif a.matte:
                col = MATTE_DECADE[(y // 10) * 10]
            jit = (rng.random() - 0.5) * 0.04
            # A ribbon: the band each year's high water covered in its last a.ribbon metres of rise.
            wet = th <= lv + jit
            dist = ndimage.distance_transform_edt(wet)
            rib = ndimage.gaussian_filter((wet & (dist <= a.ribbon_m)).astype(float), 1.0)
            pts_l, offs_l = contourpy.contour_generator(z=rib, fill_type=contourpy.FillType.OuterOffset).filled(0.5, 2.0)
            dd = ""
            for pts, offs in zip(pts_l, offs_l):
                for i in range(len(offs) - 1):
                    ring = pts[offs[i]:offs[i + 1]]
                    dd += points_to_path(ox + (ring[:, 0] + 0.5) * mm, oy + (ring[:, 1] + 0.5) * mm) + "Z"
            svg.path(dd, fill="#000000" if a.grey else col, stroke="none", fill_rule="evenodd",
                     opacity=0.022 if a.grey else (0.13 if a.matte else 0.22))
            dd = "".join(points_to_path(ox + (ln[:, 0] + 0.5) * mm, oy + (ln[:, 1] + 0.5) * mm)
                         for ln in lgen.lines(lv + jit) if len(ln) > 40)
            svg.path(dd, fill="none", stroke=col, stroke_width=0.16 if a.grey else (0.25 if a.matte else 0.35),
                     opacity=0.65 if a.grey else (0.75 if a.matte else 0.9),
                     stroke_dasharray=dash)
    svg.close_group()

    # Context elevation lines (light), roads, buildings, structures - as on sheet 11.
    gen = contourpy.contour_generator(z=ndimage.gaussian_filter(g, 2.0))
    svg.layer(L["ctx"])
    svg.open_group(clip_path=clip)
    for lv in np.arange(218.0, np.nanmax(g), 1.5):
        dd = [points_to_path(ox + (ln[:, 0] + 0.5) * mm, oy + (ln[:, 1] + 0.5) * mm) for ln in gen.lines(lv) if len(ln) > 12]
        svg.path("".join(dd), fill="none", stroke="#6a6a6a", stroke_width=0.06, opacity=0.6)
    svg.close_group()
    roads = json.load(open(os.path.join(a.overture, "roads.geojson")))["features"]
    rp = unary_union([to_map(shape(f["geometry"])).buffer(ROAD_W.get(f["properties"].get("class") or "", 4.0) * mm / 2,
                                                          cap_style="flat") for f in roads]).intersection(frame)
    svg.layer(L["roads"])
    for qq in getattr(rp, "geoms", [rp]):
        if qq.geom_type == "Polygon":
            dd = points_to_path(*np.asarray(qq.exterior.coords).T) + "Z"
            for hole in qq.interiors:
                dd += points_to_path(*np.asarray(hole.coords).T) + "Z"
            svg.path(dd, fill="#ffffff", stroke=INK, stroke_width=0.08, fill_rule="evenodd")
    svg.layer(L["blds"])
    for f in json.load(open(os.path.join(a.overture, "buildings.geojson")))["features"]:
        gg = to_map(shape(f["geometry"]))
        if gg.geom_type == "Polygon" and gg.intersects(frame):
            gg = gg.intersection(frame)
            if gg.geom_type == "Polygon":
                svg.path(points_to_path(*np.asarray(gg.exterior.coords).T) + "Z", fill="#3d3d3d", stroke=INK,
                         stroke_width=0.12)
    infra = json.load(open(os.path.join(a.overture, "infrastructure.geojson")))["features"]
    bridges = [f for f in infra if f["properties"].get("subtype") == "bridge"]
    longest = max(bridges, key=lambda f: shape(f["geometry"]).length) if bridges else None
    svg.layer(L["struct"])
    svg.open_group(clip_path=clip)
    for f in infra:
        sub = f["properties"].get("subtype")
        gg = to_map(shape(f["geometry"]))
        if not gg.intersects(frame) or (sub == "bridge" and f is not longest):
            continue
        if sub == "bridge":
            svg.path(points_to_path(*np.asarray(gg.buffer(6 * mm, cap_style="flat").exterior.coords).T) + "Z",
                     fill="#ffffff", stroke=INK, stroke_width=0.3)
        elif f["properties"].get("class") == "weir" and gg.geom_type == "LineString":
            svg.path(points_to_path(*np.asarray(gg.coords).T), fill="none", stroke=INK, stroke_width=0.6)
    svg.close_group()
    svg.layer(L["frame"])
    svg.rect(ox, oy, W, H, fill="none", stroke=INK, stroke_width=0.25)

    # ---------------------------------------------------------------- legend (Fisk-like table, upper left)
    lx, ly, lw = ox + 10, oy + 10, 122.0
    rows = [("STAGE", None, None, None)]
    rows += [(f"{n}", nm, lv, (col, hat)) for n, nm, lv, col, hat in below]
    rows += [(f"{n}", nm, lv, (col, hat)) for n, nm, lv, col, hat in above]
    rows += [(f"{n}", nm, lv, (col, hat)) for n, nm, lv, col, hat in fw]
    lh = 6.0
    hgt = (len(rows) + 3) * lh + 9 * 5.2 + 15
    k = a.legend_scale  # the whole legend scaled about its top-left corner
    for lay in (L["legend"], L["text"]):
        svg.layer(lay)
        svg.open_group(transform=f"translate({lx:.2f},{ly:.2f}) scale({k}) translate({-lx:.2f},{-ly:.2f})")
    svg.layer(L["legend"])
    svg.rect(lx, ly, lw, hgt, fill="#ffffff", stroke=INK, stroke_width=0.3)
    svg.layer(L["text"])
    svg.text(lx + 4, ly + 6, "STAGE", size=2.6, fill=INK, spacing=0.3, weight="bold")
    svg.text(lx + 22, ly + 6, "WATER LEVEL (M) · LEGEND", size=2.6, fill=INK, spacing=0.3, weight="bold")
    svg.line(lx, ly + 8.5, lx + lw, ly + 8.5, stroke=INK, stroke_width=0.2)
    yy = ly + 14
    groups = [("BELOW THE DAM (05OJ010, 1963–2007)", below), ("ABOVE THE DAM (05OJ021, 1996–2025)", above),
              ("THE FLOODWAY (CHANNEL AND OUTLET)", fw)]
    for gname, st_ in groups:
        svg.text(lx + 4, yy, gname, size=2.0, fill=INK, spacing=0.2, opacity=0.8)
        yy += lh * 0.8
        for n, nm, lv, col, hat in st_:
            svg.layer(L["legend"])
            if col:
                svg.rect(lx + 4, yy - 3.4, 12, 4.4, fill=col, stroke=INK, stroke_width=0.12, opacity=0.8)
                if hat:
                    svg.rect(lx + 4, yy - 3.4, 12, 4.4, fill=f"url(#{hat})", stroke="none")
            else:
                svg.line(lx + 4, yy - 1.2, lx + 16, yy - 1.2, stroke=INK, stroke_width=0.35)
            svg.layer(L["text"])
            svg.circle(lx + 21, yy - 1.2, 2.2, fill="#ffffff", stroke=INK, stroke_width=0.2)
            svg.text(lx + 21, yy - 0.4, n, size=2.0, fill=INK, anchor="middle", weight="bold")
            svg.text(lx + 26, yy, f"{lv:.2f}", size=2.2, fill=INK)
            svg.text(lx + 40, yy, nm, size=2.2, fill=INK)
            yy += lh
        yy += 2
    svg.line(lx, yy - 2, lx + lw, yy - 2, stroke=INK, stroke_width=0.2)
    svg.text(lx + 4, yy + 3, "YEAR RIBBONS · EACH YEAR'S HIGHEST WATER'S EDGE", size=2.2, fill=INK, spacing=0.2, weight="bold")
    yy += 8
    for i, (dec, col) in enumerate(DECADE.items()):
        x = lx + 4 + (i % 4) * 29
        y = yy + (i // 4) * 5.2
        dash = "none"
        if a.matte:
            col = MATTE_DECADE[dec]
        if a.grey:
            col, dash = GREY_DECADE[dec]
            svg.rect(x, y - 2.6, 10, 3.2, fill="#000000", stroke="none", opacity=0.08)
        else:
            svg.rect(x, y - 2.6, 10, 3.2, fill=col, stroke="none", opacity=0.35)
        svg.line(x, y - 1, x + 10, y - 1, stroke=col, stroke_width=0.45 if a.grey else 0.6, stroke_dasharray=dash)
        svg.text(x + 12, y, f"{dec}s", size=2.2, fill=INK)
    yy += 2 * 5.2 + 4
    notes = ["Bands lie between successive stages; dashed lines mark each stage's edge.",
             "Extents: water spreads from the river only through ground lower than the",
             "level (1 m lidar); the dam and the floodway channel are held apart.",
             "Below-dam levels from flow through the 2002–08 stage-flow fit (±0.4 m).",
             "Floodway levels G-H illustrate spill and depth; its record is flow only."]
    for i, t in enumerate(notes):
        svg.text(lx + 4, yy + i * 4.0, t, size=2.0, fill=INK)
    for lay in (L["legend"], L["text"]):
        svg.layer(lay)
        svg.close_group()

    # North arrow and scale bar, bottom right (as sheet 11).
    base_y = oy + H + (Hp - oy - H) / 2
    xr = ox + W
    x0s = xr - 100 * mm
    svg.layer(L["scale"])
    for i in range(10):
        svg.rect(x0s + i * 10 * mm, base_y, 10 * mm, 2.4, fill=INK if i % 2 == 0 else "#ffffff", stroke=INK,
                 stroke_width=0.15)
    svg.layer(L["text"])
    for i in range(0, 11, 2):
        svg.text(x0s + i * 10 * mm, base_y + 7, f"{i * 10}", size=2.6, fill=INK, anchor="middle")
    svg.text(xr + 3, base_y + 7, "M", size=2.6, fill=INK)
    svg.text(x0s, base_y - 3.5, f"1:{a.scale}", size=3.0, fill=INK, spacing=0.4)
    cx, cy, rr = x0s - 30, base_y + 1, 10.0
    svg.layer(L["north"])
    svg.circle(cx, cy, rr, fill="none", stroke=INK, stroke_width=0.35)
    svg.line(cx, cy + rr * 0.8, cx, cy - rr * 1.6, stroke=INK, stroke_width=0.5)
    svg.layer(L["text"])
    svg.text(cx, cy - rr * 1.6 - 2.5, "N", size=3.4, fill=INK, anchor="middle")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    svg.save(a.out)
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtm", default="data/lockport/dem/lockport_dtm_1m.tif")
    ap.add_argument("--dsm", default="data/lockport/dem/lockport_dsm_1m.tif")
    ap.add_argument("--overture", default="data/lockport/overture")
    ap.add_argument("--regimes", default="data/lockport/derived/regimes.npz")
    ap.add_argument("--level-csv", default="data/lockport/daily.csv")
    ap.add_argument("--flow-csv", default="data/lockport/daily_05OJ010.csv")
    ap.add_argument("--window", type=int, nargs=4, default=[1270, 2270, 1235, 1975])
    ap.add_argument("--dam-row", type=int, default=2135)
    ap.add_argument("--dam-cols", type=int, nargs=2, default=[1255, 1595])
    ap.add_argument("--sheet", type=float, nargs=2, default=[1524.0, 2133.6], help="mm (60 x 84 in)")
    ap.add_argument("--top", type=float, default=42.0)
    ap.add_argument("--scale", type=int, default=500)
    ap.add_argument("--px", type=float, default=0.25)
    ap.add_argument("--jpeg-q", type=int, default=88)
    ap.add_argument("--veil", type=float, default=0.35)
    ap.add_argument("--ribbon-m", type=float, default=9.0, help="m: width of each year's ribbon inside its edge")
    ap.add_argument("--water-max", type=float, default=220.3)
    ap.add_argument("--grid", type=float, default=10.0)
    ap.add_argument("--grey", action="store_true", help="greyscale: stages as greys and patterns, decades as dashes")
    ap.add_argument("--legend-scale", type=float, default=2.2)
    ap.add_argument("--matte", action="store_true", help="muted Fisk-like colours on cream paper")
    ap.add_argument("--out", default="outputs/sheets/13_water_stages.svg")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
