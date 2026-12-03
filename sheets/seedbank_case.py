"""Sheet 12 - The case for a seed bank at Lockport: four drawings.

  12a  THE WATER SCHEDULE: the site's year from its gauges - the dam's managed
       pool (05OJ021), the river below the dam (05OJ010 flow through its
       stage-flow fit), the floodway's spring runs (05OJ014), river ice and air
       temperature - and the windows each opens for the seed bank.
  12b  THE SITE BY WATER REGIME: the map of sheet 11 classed by how and when
       water reaches each metre (tools/water_regimes.py), with the seed bank,
       the experimental plots, the sensor network and the water moves.
  12c  SECTION THROUGH THE CONVERGENCE: river - seed bank - floodway channel,
       with the season's water levels, the plots, the vault and the aquifer.
  12d  SENSE AND RESPOND: the season-by-season operating matrix.

Proposals are drawn as proposals; water levels, regimes, geology and climate
are from the records. Renders to JPG with node/playwright (see the README).

    python -m sheets.seedbank_case
"""

import base64
import datetime as dt
import glob
import io
import math
import os

import contourpy
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from drawing import geology, hydrometric, terrain
from drawing.section import Section
from drawing.svg import Svg, points_to_path
from sheets.model_print import ortho

INK = "#111111"
OUT = "outputs/seedbank_case"
W2, H2 = 594.0, 420.0                       # A2 landscape
REG_COL = ["#4f7fae", "#8fc3d6", "#7fae86", "#b5c98d", "#e0d6a2", "#c98f5f", None]
REG_NAME = ["RIVER (ALWAYS WET)", "DRAWDOWN BAND · WET AUG–OCT, EXPOSED NOV–JUL", "SPRING PULSE · MOST SPRINGS",
            "OCCASIONAL · ABOUT 1 YEAR IN 10", "RARE · UP TO THE 1997 CREST", "FLOODWAY PULSE · APR–MAY, 7 YEARS IN 8",
            "UPLAND · ABOVE 1997"]
SEEDBANK = (1508, 1723)                     # DEM row, col: upland 227.4 m between river and floodway


def doy_stat(dates, values, fn, smooth=7):
    s = pd.Series(values, index=pd.to_datetime(dates))
    s = s[s.index.dayofyear <= 365]
    out = s.groupby(s.index.dayofyear).agg(fn).reindex(range(1, 366))
    out = out.interpolate(limit=20)
    return pd.Series(np.convolve(np.r_[out.values[-smooth:], out.values, out.values[:smooth]],
                                 np.ones(2 * smooth + 1) / (2 * smooth + 1), "valid")[:365], index=range(1, 366))


def title(svg, t, sub):
    svg.text(24, 24, t, size=6.0, fill=INK, spacing=0.5)
    svg.text(24, 32, sub, size=2.6, fill=INK, spacing=0.15)


# --------------------------------------------------------------------------- 12a calendar
def calendar(svg):
    du, lu, _ = hydrometric.load_wsc_daily("data/lockport/daily.csv", "level")
    dq, q, sq = hydrometric.load_wsc_daily("data/lockport/daily_05OJ010.csv", "discharge")
    dh, hh, _ = hydrometric.load_wsc_daily("data/lockport/daily_05OJ010.csv", "level")
    rating, rmse, _ = hydrometric.fit_rating(dq, q, sq, dh, hh)
    df_, fq, _ = hydrometric.load_wsc_daily("data/lockport/daily_05OJ014.csv", "discharge")
    up = [(d, v) for d, v in zip(du, lu) if v == v]
    dn = [(d, float(rating(v))) for d, v, s in zip(dq, q, sq) if v == v and s != "B" and d.year >= 1963]
    upd, upv = zip(*up)
    dnd, dnv = zip(*dn)
    U = {k: doy_stat(upd, upv, f) for k, f in (("m", "median"), ("lo", lambda x: x.quantile(.1)), ("hi", lambda x: x.quantile(.9)))}
    D = {k: doy_stat(dnd, dnv, f) for k, f in (("m", "median"), ("lo", lambda x: x.quantile(.1)), ("hi", lambda x: x.quantile(.9)))}
    fwy = pd.Series([v > 1 for v in fq], index=pd.to_datetime(df_))
    fw_frac = fwy.groupby(fwy.index.dayofyear).mean().reindex(range(1, 366)).fillna(0)
    ice = pd.Series([s == "B" for s in sq], index=pd.to_datetime(dq))
    ice_frac = ice.groupby(ice.index.dayofyear).mean().reindex(range(1, 366)).fillna(0)
    cl = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob("data/lockport/climate/en_climate_daily_MB_5023222_*.csv"))])
    cl = cl.dropna(subset=["Mean Temp (°C)"])
    T = doy_stat(pd.to_datetime(cl["Date/Time"]), cl["Mean Temp (°C)"].values, "mean", smooth=10)

    x0, x1 = 60.0, 470.0
    X = lambda d: x0 + (np.asarray(d) - 1) / 364 * (x1 - x0)
    # Panel 1: water levels.
    py0, py1, z0, z1 = 50.0, 210.0, 216.5, 225.8
    Y = lambda z: py1 - (np.asarray(z) - z0) / (z1 - z0) * (py1 - py0)
    days = np.arange(1, 366)
    # Seasonal windows behind everything.
    wins = [(1, 90, "WINTER: RIVER ICE, FROZEN AIR"), (91, 152, "SPRING PULSE + FLOODWAY RUNS"),
            (153, 212, "SUMMER"), (213, 304, "AUTUMN POOL HELD HIGH"), (305, 334, "NOVEMBER DRAWDOWN"),
            (335, 365, "WINTER")]
    for i, (a, b, lab) in enumerate(wins):
        svg.rect(X(a), py0 - 8, X(b) - X(a), 330 - py0 + 8, fill="#f3f3f3" if i % 2 else "#ffffff", stroke="none")
        svg.text(X(a) + 1.5, py0 - 3, lab, size=2.0, fill=INK, spacing=0.15)
    for z in np.arange(217, 225.1, 1):
        svg.line(x0, float(Y(z)), x1, float(Y(z)), stroke="#cccccc", stroke_width=0.1)
        svg.text(x0 - 2, float(Y(z)) + 0.8, f"{z:.0f} M", size=2.0, fill=INK, anchor="end")
    for k, (a, b, col, lab) in enumerate(((U["lo"], U["hi"], "#8fc3d6", "ABOVE THE DAM (05OJ021, 1996–2025)"),
                                          (D["lo"], D["hi"], "#7fae86", "BELOW THE DAM (05OJ010 FLOW → LEVEL, 1963–2007)"))):
        pts = [(X(d), Y(v)) for d, v in zip(days, a.values) if v == v] + \
              [(X(d), Y(v)) for d, v in zip(days[::-1], b.values[::-1]) if v == v]
        svg.path("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + "Z", fill=col, stroke="none", opacity=0.6)
    for S_, lab in ((U["m"], "ABOVE THE DAM · MEDIAN, 10–90% BAND"), (D["m"], "BELOW THE DAM · MEDIAN, 10–90% BAND")):
        v = S_.values
        svg.path(points_to_path(X(days), np.where(np.isfinite(v), Y(v), np.nan)), fill="none", stroke=INK, stroke_width=0.45)
    svg.text(X(250), float(Y(U["m"][250])) - 3, "THE POOL: CURTAINS DOWN, HELD HIGH", size=2.3, fill=INK, anchor="middle")
    svg.text(X(250), float(Y(D["m"][250])) + 5, "BELOW THE DAM", size=2.3, fill=INK, anchor="middle")
    # Head across the dam.
    head = (U["m"] - D["m"]).values
    k = int(np.nanargmax(head))
    svg.line(X(k + 1), float(Y(D["m"][k + 1])), X(k + 1), float(Y(U["m"][k + 1])), stroke=INK, stroke_width=0.35)
    svg.text(X(k + 1) + 2, float(Y((U["m"][k + 1] + D["m"][k + 1]) / 2)), f"{head[k]:.1f} M OF HEAD ACROSS THE DAM",
             size=2.3, fill=INK)
    svg.line(x0, float(Y(225.16)), x1, float(Y(225.16)), stroke=INK, stroke_width=0.15, stroke_dasharray="1.5 1")
    svg.text(x1 + 2, float(Y(225.16)) + 0.8, "1997 CREST ABOVE DAM", size=2.0, fill=INK)
    svg.line(x0, float(Y(223.3)), x1, float(Y(223.3)), stroke="#c98f5f", stroke_width=0.3, stroke_dasharray="3 1")
    svg.text(x1 + 2, float(Y(223.3)) + 0.8, "FLOODWAY OUTLET CREST 223.3", size=2.0, fill=INK)
    svg.text(x0, py1 + 7, "WATER LEVEL, M", size=2.2, fill=INK, spacing=0.2)
    # Panel 2: floodway runs and river ice.
    yb = 225.0
    for lab, s, col in (("FLOODWAY RUNNING · SHARE OF YEARS (05OJ014, 1969–76)", fw_frac, "#c98f5f"),
                        ("RIVER ICE-COVERED · SHARE OF YEARS (05OJ010 B FLAGS)", ice_frac, "#6b6b6b")):
        svg.text(x0, yb - 2, lab, size=2.2, fill=INK, spacing=0.2)
        h = 18.0
        pts = [(X(d), yb + h - v * h) for d, v in zip(days, s.values)]
        svg.path("M" + f"{X(1):.2f},{yb + h:.2f}" + "".join(f"L{x:.2f},{y:.2f}" for x, y in pts) + f"L{X(365):.2f},{yb + h:.2f}Z",
                 fill=col, stroke="none", opacity=0.8)
        svg.line(x0, yb + h, x1, yb + h, stroke=INK, stroke_width=0.15)
        yb += 30
    # Panel 3: air temperature.
    t0, t1 = yb + 2, yb + 42
    TY = lambda t: t1 - (np.asarray(t) + 25) / 50 * (t1 - t0)
    svg.text(x0, t0 - 4, "MEAN DAILY AIR TEMPERATURE, °C (WINNIPEG A, 2002–08)", size=2.2, fill=INK, spacing=0.2)
    svg.line(x0, float(TY(0)), x1, float(TY(0)), stroke=INK, stroke_width=0.15, stroke_dasharray="1 1")
    for t in (-20, 0, 20):
        svg.text(x0 - 2, float(TY(t)) + 0.8, f"{t:+d}" if t else "0", size=2.0, fill=INK, anchor="end")
    tv = T.values
    svg.path(points_to_path(X(days), TY(tv)), fill="none", stroke=INK, stroke_width=0.4)
    cold = tv < -5
    for d in days[cold][::2]:
        svg.line(X(d), float(TY(0)), X(d), float(TY(tv[d - 1])), stroke="#6b8fb5", stroke_width=0.25, opacity=0.6)
    svg.text(X(30), float(TY(-18)) + 6, "FREE COLD: AIR BELOW −5 °C FOR ~" + f"{int(cold.sum())} DAYS", size=2.2, fill=INK)
    for mth in range(1, 13):
        d = dt.date(2001, mth, 1).timetuple().tm_yday
        svg.line(X(d), t1, X(d), t1 + 2, stroke=INK, stroke_width=0.2)
        svg.text(X(d) + 1, t1 + 6, dt.date(2001, mth, 1).strftime("%b").upper(), size=2.2, fill=INK)
    # Right column: what each window gives the seed bank.
    rx = 488
    notes = [
        ("WINTER (DEC–MAR)", ["Air below −5 °C for months: free cooling for the", "seed vault (−18 °C storage). Ice on the river:",
                              "cold stratification of autumn-sown plots."]),
        ("SPRING (APR–MAY)", ["The river's pulse and the floodway's runs bring", "silt and seed: flood-timed recruitment trials",
                              "(elm, aspen, willow); floodway plots drown and", "drain on a schedule set upstream."]),
        ("SUMMER (JUN–JUL)", ["Low, steady water below the dam: growing", "season for the upland plots; the pool rising."]),
        ("AUTUMN (AUG–OCT)", [f"The pool held about {np.nanmax(head):.1f} m above the river:", "gravity head to water the plots below the dam",
                              "and to drive wetland filter cells, no pumps.", "Seed harvest season."]),
        ("NOVEMBER", ["The pool drops ~3.5 m: the drawdown band is", "bared. Sow seeds that need winter cold;",
                      "record what the pool leaves behind."]),
    ]
    yy = 52
    svg.text(rx, yy - 8, "WHAT EACH WINDOW GIVES THE SEED BANK", size=2.6, fill=INK, spacing=0.25)
    for head_, lines in notes:
        svg.text(rx, yy, head_, size=2.4, fill=INK, spacing=0.2, weight="bold")
        for j, ln in enumerate(lines):
            svg.text(rx, yy + 4 + j * 3.4, ln, size=2.2, fill=INK)
        yy += 8 + len(lines) * 3.4
    print(f"max head {np.nanmax(head):.2f} m on day {k + 1}; cold days {int(cold.sum())}")


# --------------------------------------------------------------------------- 12b map
def site_map(svg):
    d = np.load("data/lockport/derived/regimes.npz")
    cls, (r0, r1, c0, c1), st = d["cls"], d["win"], int(d["st"])
    scale = 2700
    mm = 1000.0 / scale
    W, H = (c1 - c0) * mm, (r1 - r0) * mm
    ox, oy = 24.0, 40.0
    dtm, _, _ = terrain.load_dem("data/lockport/dem/lockport_dtm_1m.tif")
    dsm, _, _ = terrain.load_dem("data/lockport/dem/lockport_dsm_1m.tif")
    img, _ = ortho(dtm, dsm, (r0, r1, c0, c1), 0.5, 220.3, np.random.default_rng(3))
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    svg.image(ox, oy, W, H, "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), opacity=0.85)
    clip = svg.clip_rect(ox, oy, W, H)
    svg.open_group(clip_path=clip)
    for k_, col in enumerate(REG_COL):
        if col is None:
            continue
        m = ndimage.gaussian_filter((cls == k_).astype(float), 0.8)
        pts_l, offs_l = contourpy.contour_generator(z=m, fill_type=contourpy.FillType.OuterOffset).filled(0.5, 2.0)
        dd = ""
        for pts, offs in zip(pts_l, offs_l):
            for i in range(len(offs) - 1):
                ring = pts[offs[i]:offs[i + 1]]
                dd += points_to_path(ox + (ring[:, 0] + 0.5) * st * mm, oy + (ring[:, 1] + 0.5) * st * mm) + "Z"
        svg.path(dd, fill=col, stroke="none", fill_rule="evenodd", opacity=0.55 if k_ else 0.35)
    svg.close_group()
    svg.rect(ox, oy, W, H, fill="none", stroke=INK, stroke_width=0.3)

    def P(row, col):
        return ox + (col - c0) * mm, oy + (row - r0) * mm

    # Model rectangles (faint).
    for key, (a, b, c, e) in (("A", (2030, 2250, 1245, 1645)), ("B", (1300, 1520, 1490, 1890)), ("C", (1705, 1925, 1560, 1960))):
        x, y = P(a, c)
        svg.rect(x, y, (e - c) * mm, (b - a) * mm, fill="none", stroke=INK, stroke_width=0.2, stroke_dasharray="1.5 1",
                 opacity=0.6)
        svg.text(x + 1, y + 3.2, f"MODEL {key}", size=1.8, fill=INK, opacity=0.8)
    # Plots (proposals): numbered outlines.
    # Each plot = the cells of its water regime inside a search box (DEM rows/cols), outlined.
    plots = [
        ("P1", (1,), (2140, 2270, 1235, 1330)),
        ("P2", (2, 3), (1800, 2070, 1540, 1700)),
        ("P3", (5,), (1450, 1660, 1800, 1975)),
        ("P4", (2, 3), (1300, 1470, 1620, 1830)),
        ("P5", (6,), (1530, 1690, 1690, 1800)),
        ("P6", (3, 4), (1590, 1800, 1560, 1700)),
    ]
    for code, kinds, (ra, rb, ca, cb) in plots:
        m = np.isin(cls, kinds)
        boxm = np.zeros_like(m)
        boxm[(ra - r0) // st:(rb - r0) // st, (ca - c0) // st:(cb - c0) // st] = True
        m = ndimage.binary_opening(m & boxm, iterations=1)
        lab, nl = ndimage.label(m)
        if nl == 0:
            continue
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        sm = ndimage.gaussian_filter(m.astype(float), 1.0)
        for ln in contourpy.contour_generator(z=sm).lines(0.5):
            if len(ln) > 8:
                svg.path(points_to_path(ox + (ln[:, 0] + 0.5) * st * mm, oy + (ln[:, 1] + 0.5) * st * mm) + "Z",
                         fill="none", stroke=INK, stroke_width=0.55)
        ys, xs = np.nonzero(m)
        j = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        cx, cy = ox + (xs[j] + 0.5) * st * mm, oy + (ys[j] + 0.5) * st * mm
        svg.circle(cx, cy, 3.0, fill="#ffffff", stroke=INK, stroke_width=0.3)
        svg.text(cx, cy + 1.0, code, size=2.4, fill=INK, anchor="middle", weight="bold")
        sxx, syy = cx + 5.5, cy
        svg.path(f"M{sxx:.2f},{syy - 2.2:.2f}L{sxx + 1.9:.2f},{syy + 1.1:.2f}L{sxx - 1.9:.2f},{syy + 1.1:.2f}Z", fill="#ffffff",
                 stroke=INK, stroke_width=0.3)
        print(code, f"{m.sum() * st * st / 1e4:.2f} ha")
    # Seed bank.
    sx, sy = P(*SEEDBANK)
    svg.rect(sx - 6, sy - 4, 12, 8, fill=INK, stroke="none")
    svg.text(sx + 8, sy + 1, "SEED BANK", size=2.8, fill=INK, weight="bold", spacing=0.2)
    svg.text(sx + 8, sy + 4.5, "227.4 M · ABOVE 1997 BY 4.3 M", size=1.9, fill=INK)
    # Water moves (proposals).
    gx = [P(2190, 1610), P(2080, 1640), P(1900, 1655), P(1760, 1650)]
    svg.path("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in gx), fill="none", stroke="#2f5f8f", stroke_width=0.6,
             stroke_dasharray="3 1.2")
    svg.text(gx[1][0] + 2, gx[1][1], "GRAVITY LINE FROM THE AUTUMN POOL", size=1.9, fill="#2f5f8f")
    svg.text(gx[1][0] + 2, gx[1][1] + 2.8, "(5–6 M OF HEAD) TO P2 AND P6", size=1.9, fill="#2f5f8f")
    svg.circle(sx, sy + 6, 1.4, fill="none", stroke=INK, stroke_width=0.35)
    svg.text(sx - 3, sy + 11, "AQUIFER WELL · CARBONATE AT ~18 M", size=1.9, fill=INK, anchor="end")
    # Sensors: one station in each plot, at the seed bank, and the existing gauges.
    sens = [(SEEDBANK[0] + 12, SEEDBANK[1] + 25)]
    for r, c in sens:
        x, y = P(r, c)
        svg.path(f"M{x:.2f},{y - 2.2:.2f}L{x + 1.9:.2f},{y + 1.1:.2f}L{x - 1.9:.2f},{y + 1.1:.2f}Z", fill="none",
                 stroke=INK, stroke_width=0.3)
    for (r, c), lab in (((2100, 1440), "WSC GAUGES AT THE DAM (05OJ021 ABOVE, 05OJ010 BELOW)"),
                        ((1430, 1870), "FLOODWAY GAUGE (05OJ014)")):
        x, y = P(r, c)
        svg.path(f"M{x:.2f},{y - 2.6:.2f}L{x + 2.3:.2f},{y + 1.3:.2f}L{x - 2.3:.2f},{y + 1.3:.2f}Z", fill=INK, stroke="none")
        svg.text(x + 3, y + 1, lab, size=1.8, fill=INK)
    # North arrow and scale bar.
    nx, ny = ox + W + 20, oy + H - 22
    svg.circle(nx, ny, 3.5, fill="none", stroke=INK, stroke_width=0.25)
    svg.line(nx, ny + 2.8, nx, ny - 6, stroke=INK, stroke_width=0.35)
    svg.text(nx, ny - 7, "N", size=2.2, fill=INK, anchor="middle")
    bx, by = ox + W + 32, oy + H - 22
    for i in range(5):
        svg.rect(bx + i * 50 * mm, by, 50 * mm, 1.6, fill=INK if i % 2 == 0 else "#ffffff", stroke=INK,
                 stroke_width=0.12)
    svg.text(bx, by + 5, "0", size=2.0, fill=INK)
    svg.text(bx + 250 * mm, by + 5, "250 M", size=2.0, fill=INK, anchor="middle")
    svg.text(bx, by - 3, f"1:{scale:,} (ON A2)", size=2.0, fill=INK)
    # Legend and plot notes.
    lx, ly = ox + W + 14, 46
    svg.text(lx, ly, "WATER REGIME (FROM THE GAUGE RECORDS)", size=2.6, fill=INK, spacing=0.2)
    ly += 5
    for col, name in zip(REG_COL, REG_NAME):
        if col:
            svg.rect(lx, ly - 2.6, 6, 3.4, fill=col, stroke="none", opacity=0.7)
        else:
            svg.rect(lx, ly - 2.6, 6, 3.4, fill="#ffffff", stroke=INK, stroke_width=0.15)
        svg.text(lx + 8, ly, name, size=2.2, fill=INK)
        ly += 5
    ly += 4
    svg.text(lx, ly, "EXPERIMENTAL PLOTS · EACH A PROTOTYPE PARK TYPE", size=2.6, fill=INK, spacing=0.2)
    ly += 6
    texts = {
        "P1": ["Drawdown terraces above the dam: wet meadow and sedge", "on a managed tide; test sowing dates against the pool."],
        "P2": ["Flood-timed recruitment: elm, cottonwood, willow and", "dogwood seed matched to the spring recession."],
        "P3": ["Floodway pulse prairie: tallgrass and wet prairie", "drowned and drained by the floodway's spring runs."],
        "P4": ["Tailwater filter wetland: harvested cattail cells", "below the outlet, catching floodway silt and phosphorus."],
        "P5": ["Upland: oak savanna, aspen parkland, dry prairie; local", "seed beside the same species from 600–800 km south."],
        "P6": ["Living shoreline: dogwood, willow and cord grass", "against ice scour on the east bank."],
    }
    for code, (a, b) in texts.items():
        svg.text(lx, ly, code, size=2.4, fill=INK, weight="bold")
        svg.text(lx + 7, ly, a, size=2.2, fill=INK)
        svg.text(lx + 7, ly + 3.3, b, size=2.2, fill=INK)
        ly += 9
    ly += 3
    svg.text(lx, ly, "NETWORK", size=2.6, fill=INK, spacing=0.2)
    ly += 5
    svg.path(f"M{lx + 3:.2f},{ly - 3.2:.2f}L{lx + 5:.2f},{ly:.2f}L{lx + 1:.2f},{ly:.2f}Z", fill="none", stroke=INK, stroke_width=0.3)
    svg.text(lx + 8, ly, "Station: soil moisture + temperature at 3 depths, water", size=2.2, fill=INK)
    svg.text(lx + 8, ly + 3.3, "level, air, light, wind, sound (the instrument's sensors)", size=2.2, fill=INK)
    ly += 8
    svg.path(f"M{lx + 3:.2f},{ly - 3.2:.2f}L{lx + 5:.2f},{ly:.2f}L{lx + 1:.2f},{ly:.2f}Z", fill=INK, stroke="none")
    svg.text(lx + 8, ly, "Existing real-time gauges the seed bank reads", size=2.2, fill=INK)
    ly += 8
    svg.text(lx, ly, "Plots, building, lines and stations are proposals; regimes,", size=2.0, fill=INK, opacity=0.8)
    svg.text(lx, ly + 3, "levels and the 1997 crest are from the records.", size=2.0, fill=INK, opacity=0.8)


# --------------------------------------------------------------------------- 12c section
def section(svg):
    dtm, _, _ = terrain.load_dem("data/lockport/dem/lockport_dtm_1m.tif")
    lv = np.load("data/lockport/derived/regimes.npz")["levels"]
    winter_up, autumn_up, c97_up, dn_q2, dn_q10, dn_97 = lv
    # Line from the river (west) through the seed bank to the floodway channel (east).
    a, b = np.array([1505.0, 1560.0]), np.array([1560.0, 1930.0])
    L = float(np.hypot(*(b - a)))
    n = int(L)
    rr, cc = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    z = ndimage.gaussian_filter1d(np.array([dtm[int(round(r)), int(round(c))] for r, c in zip(rr, cc)]), 1.5)
    ch = np.arange(n, dtype=float)
    hs = 1000.0 / 1000
    vs = 1000.0 / 200
    z_top, z_bot = 236.0, 200.0
    sec = Section(40, 60, 1000, 200, z_top)
    # Geology.
    geology.draw_layers(svg, sec, ch, cc, z, lambda c: float(dtm[1530, int(c)]), z_bot, INK, weight=0.08, label=True)
    svg.path(sec.path(ch, z), fill="none", stroke=INK, stroke_width=0.4)
    # Water levels.
    river = ch < 70
    fwc = ch > n - 120
    for zz, lab, dash in ((217.4, "WINTER RIVER 217.4", None), (dn_q2, f"SPRING PULSE {dn_q2:.1f} (MOST YEARS)", "3 1"),
                          (dn_q10, f"1 IN 10 {dn_q10:.1f}", "1.5 1"), (dn_97, f"1997 CREST {dn_97:.1f} (EST.)", "0.6 0.8")):
        xs = ch[z <= zz + 0.01]
        if not len(xs):
            continue
        wet = np.where((z <= zz) & (ch < n * 0.45), zz, np.nan)
        svg.path(sec.path(ch, wet), fill="none", stroke="#2f5f8f", stroke_width=0.35, stroke_dasharray=dash or "none")
        k = np.nanargmax(np.where(np.isfinite(wet), ch, np.nan)) if np.isfinite(wet).any() else 0
        svg.text(sec.X(k) + 2, float(sec.Y(zz)) - 0.6, lab, size=2.0, fill="#2f5f8f")
    fw_level = 223.3
    wet = np.where((z <= fw_level) & (ch > n * 0.6), fw_level, np.nan)
    svg.path(sec.path(ch, wet), fill="none", stroke="#c98f5f", stroke_width=0.45, stroke_dasharray="3 1")
    if np.isfinite(wet).any():
        k = int(np.nanmin(np.where(np.isfinite(wet), ch, np.nan)))
        svg.text(sec.X(k) - 2, float(sec.Y(fw_level)) - 1.0, "FLOODWAY RUNNING: ABOVE ITS OUTLET CREST 223.3 (APR–MAY)",
                 size=2.0, fill="#9a5f2f", anchor="end")
    # Seed bank: at the chainage nearest SEEDBANK.
    k = int(np.argmin(np.hypot(rr - SEEDBANK[0], cc - SEEDBANK[1])))
    zg = float(z[k])
    bw, bh = 30.0, 7.0
    x0, x1 = sec.X(k - bw / 2), sec.X(k + bw / 2)
    svg.rect(x0, float(sec.Y(zg + bh)), x1 - x0, float(sec.Y(zg) - sec.Y(zg + bh)), fill="#ffffff", stroke=INK, stroke_width=0.5)
    svg.rect(x0 + 3, float(sec.Y(zg)), x1 - x0 - 6, float(sec.Y(zg - 3.0) - sec.Y(zg)), fill=INK, stroke="none")
    svg.text((x0 + x1) / 2, float(sec.Y(zg - 1.5)) + 0.8, "VAULT −18 °C", size=2.0, fill="#ffffff", anchor="middle")
    svg.text((x0 + x1) / 2, float(sec.Y(zg + bh)) - 2, "SEED BANK · LAB · DRYING", size=2.2, fill=INK, anchor="middle", weight="bold")
    # Roll-up curtains on the facade (after the dam's Caméré curtains).
    for xx in np.linspace(x0 + 1, x1 - 1, 9):
        svg.line(xx, float(sec.Y(zg + bh - 0.5)), xx, float(sec.Y(zg + 0.5)), stroke=INK, stroke_width=0.12, opacity=0.6)
    svg.text(x0 - 2, float(sec.Y(zg + bh)) + 1, "ROLL-UP LATH CURTAINS (AFTER THE DAM'S):", size=1.9, fill=INK, anchor="end")
    svg.text(x0 - 2, float(sec.Y(zg + bh)) + 4, "OPEN / CLOSE TO SUN, WIND AND COLD", size=1.9, fill=INK, anchor="end")
    kd = int(np.argmax(z))
    svg.text(sec.X(kd), float(sec.Y(z[kd])) - 2, f"FLOODWAY DIKE {z[kd]:.1f} M", size=1.9, fill=INK, anchor="middle")
    # Well to the aquifer.
    top_c = geology.interfaces(np.array([cc[k]]), lambda c: zg)["carbonate"][0]
    svg.line(sec.X(k), float(sec.Y(zg - 3)), sec.X(k), float(sec.Y(top_c - 6)), stroke=INK, stroke_width=0.5)
    svg.text(sec.X(k) + 3, float(sec.Y(top_c - 3)), "WELL TO THE CARBONATE AQUIFER: STEADY ~5–6 °C (TYPICAL)", size=2.0, fill=INK)
    svg.text(sec.X(k) + 3, float(sec.Y(top_c - 3)) + 3, "PRE-COOLS THE VAULT IN SUMMER; WATERS PLOTS IN DROUGHT", size=2.0, fill=INK)
    # Plots along the section.
    kd = int(np.argmax(z))
    for code, c0_, c1_ in (("P6 LIVING SHORELINE", 64, 78), ("P2 RECRUITMENT", 79, 93), ("P5 UPLAND", k + 18, kd - 8),
                           ("P3 FLOODWAY PULSE PRAIRIE", n - 110, n - 10)):
        zz = np.nanmax(z[int(c0_):int(c1_)])
        y = float(sec.Y(zz)) - 6
        svg.line(sec.X(c0_), y, sec.X(c1_), y, stroke=INK, stroke_width=0.3)
        for xx in (sec.X(c0_), sec.X(c1_)):
            svg.line(xx, y - 1, xx, y + 1, stroke=INK, stroke_width=0.3)
        svg.text(sec.X((c0_ + c1_) / 2), y - 1.5, code, size=2.0, fill=INK, anchor="middle")
    for zz in range(205, 236, 5):
        svg.text(36, float(sec.Y(zz)) + 0.7, f"{zz}", size=1.9, fill=INK, anchor="end")
    svg.text(sec.X(0), float(sec.Y(z_bot)) + 6, "RED RIVER ←", size=2.2, fill=INK)
    svg.text(sec.X(n - 1), float(sec.Y(z_bot)) + 6, "→ FLOODWAY CHANNEL", size=2.2, fill=INK, anchor="end")
    svg.text(40, float(sec.Y(z_bot)) + 14, f"SECTION THROUGH THE CONVERGENCE · {n} M · HORIZONTAL 1:1,000, VERTICAL 1:200 (×5) · "
             "GEOLOGY FROM THE TWO WELL LOGS · WATER LEVELS FROM THE GAUGES", size=2.2, fill=INK, spacing=0.15)


# --------------------------------------------------------------------------- 12d matrix
def matrix(svg):
    cols = ["SEASON", "WATER (FROM THE GAUGES)", "THE SEED BANK SENSES", "THE ARCHITECTURE RESPONDS", "THE PLOTS RESPOND",
            "THE COLLECTION"]
    w = [42, 92, 92, 100, 100, 92]
    rows = [
        ("WINTER\nDEC–MAR", "River ice ~145 days. Pool low\n(~220 m). Floodway dry.",
         "Air below −5 °C; snow depth;\nice thickness; frost in the plots.",
         "Vault cooled by outside air:\ncompressors idle. Curtains\nclosed against wind; snow\nheld on the roof as insulation.",
         "Autumn-sown seed stratifies\nnaturally in the drawdown band\n(P1) and on the uplands (P5).",
         "Long-term storage at −18 °C.\nGermination tests indoors."),
        ("SPRING\nAPR–MAY", "Break-up and the spring pulse;\nfloodway runs 7 years in 8 for\n12–43 days; levels forecast.",
         "Real-time gauges; break-up;\nfloodway gate operation; soil\nsaturation; silt depth.",
         "Low doors and sluices closed\nbefore the crest; the building\nstands 4 m above 1997.",
         "P2 and P3 flooded on schedule;\nsilt logged per plot; P4 cells\nopened to catch floodway silt.",
         "Collect elm, aspen, willow seed\nas it falls on the receding\nwater (viable for weeks)."),
        ("SUMMER\nJUN–JUL", "Below the dam low and steady;\nthe pool rising.",
         "Soil moisture; heat; light;\nwind; pollinator sound.",
         "Curtains drawn for shade and\ncross-ventilation; the aquifer\npre-cools the vault.",
         "Uplands grow; drought trials\nwatered from the well only\nwhen the soil sensors say so.",
         "Seed cleaning, drying,\nviability testing."),
        ("AUTUMN\nAUG–OCT", "Pool held high (~223.5 m):\n5–6 m of head over the\nriver below.",
         "Pool level; plot moisture;\nripening (light, degree-days).",
         "Gravity intake opens: the\npool waters P2 and P6 and\nruns P4 without pumps.",
         "Fall sowing; dogwood and\nwillow cuttings planted in P6.",
         "Main harvest: dogwood, oak,\nmaple, milkweed, grasses."),
        ("NOVEMBER", "Curtains lifted: the pool drops\n~3.5 m in days.",
         "The falling pool; mud exposed;\nfirst frost.",
         "Intake closed and drained\nbefore freeze-up.",
         "P1 bared: sow seed that needs\nwinter cold; map what the\npool left behind.",
         "Seed lots dried and sealed;\ninto the vault."),
    ]
    x0, y0 = 24.0, 48.0
    cx = [x0]
    for ww in w[:-1]:
        cx.append(cx[-1] + ww)
    for c, h in zip(cx, cols):
        svg.text(c + 1.5, y0, h, size=2.6, fill=INK, spacing=0.2, weight="bold")
    svg.line(x0, y0 + 2.5, x0 + sum(w), y0 + 2.5, stroke=INK, stroke_width=0.4)
    y = y0 + 9
    for i, r in enumerate(rows):
        hgt = max(len(t.split("\n")) for t in r) * 4.4 + 8
        if i % 2 == 0:
            svg.rect(x0, y - 5, sum(w), hgt, fill="#f2f2f2", stroke="none")
        for j, (c, t) in enumerate(zip(cx, r)):
            for k, ln in enumerate(t.split("\n")):
                svg.text(c + 1.5, y + k * 4.4, ln, size=2.9 if j == 0 else 2.6, fill=INK, weight="bold" if j == 0 else None)
        y += hgt
    svg.line(x0, y - 5, x0 + sum(w), y - 5, stroke=INK, stroke_width=0.4)
    for c in cx[1:]:
        svg.line(c, y0 - 4, c, y - 5, stroke="#bbbbbb", stroke_width=0.15)
    y += 6
    loop = ["THE LOOP: the gauges already broadcast the river's state every few minutes. The seed bank reads them together with",
            "its own stations (the instrument's sensors: temperature, distance, light, humidity, sound, plus soil and water) and acts:",
            "opening and closing curtains, sluices and the intake; choosing when to sow, harvest and cool. Every action and its",
            "outcome is logged beside the seed lot it affected, so each plot becomes a documented recipe for building a park."]
    for k, ln in enumerate(loop):
        svg.text(x0, y + k * 4.4, ln, size=2.6, fill=INK)


def render(name):
    import subprocess
    svgp = os.path.abspath(f"{OUT}/{name}.svg")
    pngp = os.path.abspath(f"{OUT}/{name}.png")
    js = os.path.abspath(f"{OUT}/_render.js")
    open(js, "w").write("""const { chromium } = require('/opt/node22/lib/node_modules/playwright');
(async () => { const [svg, png, w, h] = process.argv.slice(2);
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: 2.2 });
  await p.goto('file://' + svg); await p.screenshot({ path: png, clip: { x: 0, y: 0, width: +w, height: +h } }); await b.close(); })();""")
    w, h = round(W2 * 96 / 25.4), round(H2 * 96 / 25.4)
    subprocess.run(["node", js, svgp, pngp, str(w), str(h)], check=True)
    Image.open(pngp).convert("RGB").save(f"{OUT}/{name}.jpg", quality=90)
    os.remove(pngp)
    os.remove(js)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn, t, sub in (
        ("12a_water_schedule", calendar, "1 · THE SITE'S WATER SCHEDULE",
         "A managed pool above the dam, a river pulse below it, a floodway that runs in spring: three timetables, each a window for the seed bank."),
        ("12b_site_by_water_regime", site_map, "2 · THE SITE BY WATER REGIME, AND THE PROPOSAL",
         "Every metre classed by how and when water reaches it. The seed bank sits on the one upland that sees every regime."),
        ("12c_section_convergence", section, "3 · SECTION THROUGH THE CONVERGENCE",
         "River, seed bank and floodway channel on one line: the season's water, the plots, the vault and the aquifer below."),
        ("12d_sense_and_respond", matrix, "4 · SENSE AND RESPOND",
         "The seed bank reads the river's gauges and its own sensors, and answers season by season."),
    ):
        svg = Svg(W2, H2)
        svg.layer("SHEET")
        title(svg, t, sub)
        fn(svg)
        svg.save(f"{OUT}/{name}.svg")
        render(name)
        print("wrote", name)


if __name__ == "__main__":
    main()
