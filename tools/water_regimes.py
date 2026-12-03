"""Water regimes of the Lockport site, for the seed-bank case (sheet 12).

Each 2 m cell of the site map is classed by how and when water reaches it,
from the gauge records:

  - above the dam (05OJ021, 1996-2025): the pool is held near 220 m from
    winter to early summer and raised to about 223.5 m from August to
    October (curtains down), then dropped in November - a scheduled,
    managed tide. DRAWDOWN BAND: ground between the winter pool and the
    90th-percentile autumn pool (223.6 m): wet Aug-Oct, exposed Nov-Jul.
  - below the dam (05OJ010 flow 1962-2007 through its 2002-08 stage-flow
    fit): SPRING PULSE: ground reached by the median annual high water;
    OCCASIONAL: reached by the 1-in-10-year high; RARE: up to the 1997
    crest. Above the dam, RARE is up to the 1997 crest (225.16 m, measured).
  - FLOODWAY PULSE: the floodway channel (traced as on sheets 05-06): dry
    most of the year, running in April-May in 7 of the 8 years on record
    (05OJ014, 1969-76), for 12-43 days.
  - UPLAND: above all of these.

Writes data/lockport/derived/regimes.npz (class grid, window, cell, levels).

    python -m tools.water_regimes
"""

import datetime as dt

import numpy as np

from drawing import hydrometric, terrain

CLASSES = ["WATER", "DRAWDOWN BAND", "SPRING PULSE", "OCCASIONAL", "RARE", "FLOODWAY PULSE", "UPLAND"]


def main():
    win = (1270, 2270, 1235, 1975)
    st = 2
    dam_row, dam_cols = 2135, (1255, 1595)
    dem, _, _ = terrain.load_dem("data/lockport/dem/lockport_dtm_1m.tif")
    r0, r1, c0, c1 = win
    g = dem[r0:r1:st, c0:c1:st].astype(float)
    g = np.where(np.isfinite(g), g, np.nanmax(g))
    dam = (dam_row - r0) // st
    _, w_up, w_dn = terrain.river_reaches(g, dam, 223.2, min_cells=150, keep_near=10)
    barrier = np.zeros(g.shape, bool)
    barrier[dam - 1:dam + 2, (dam_cols[0] - c0) // st:(dam_cols[1] - c0) // st] = True
    # Floodway channel: traced in a large window from its bed upstream, cropped.
    R0, R1, C0, C1 = 1150, 2950, 700, 2900
    big = dem[R0:R1:st, C0:C1:st]
    sr, sc = (2586 - R0) // st, (2356 - C0) // st
    box = big[sr - 15:sr + 15, sc - 30:sc + 30]
    k = np.unravel_index(np.nanargmin(box), box.shape)
    seed = (sr - 15 + k[0], sc - 30 + k[1])
    ch_big = terrain.flood(big, float(big[seed]) + 1.5, seed)
    oy, ox = (r0 - R0) // st, (c0 - C0) // st
    channel = ch_big[oy:oy + g.shape[0], ox:ox + g.shape[1]]
    floodable = np.where(barrier | channel, np.inf, g)

    def reach(water, level):
        return terrain.flood(floodable, level, water)

    # Levels from the records.
    du, lu, _ = hydrometric.load_wsc_daily("data/lockport/daily.csv", "level")
    up = {d: v for d, v in zip(du, lu) if v == v}
    winter_pool = float(np.median([v for d, v in up.items() if d.month in (3,)]))
    autumn_p90 = float(np.percentile([v for d, v in up.items() if d.month in (8, 9, 10)], 90))
    crest97_up = max(v for d, v in up.items() if d.year == 1997)
    dq, q, sq = hydrometric.load_wsc_daily("data/lockport/daily_05OJ010.csv", "discharge")
    dh, hh, _ = hydrometric.load_wsc_daily("data/lockport/daily_05OJ010.csv", "level")
    rating, rmse, _ = hydrometric.fit_rating(dq, q, sq, dh, hh)
    ann = {}
    for d, v, s in zip(dq, q, sq):
        if v == v and s != "B" and 1963 <= d.year <= 2007:
            ann[d.year] = max(ann.get(d.year, 0), v)
    amax = np.array(sorted(ann.values()))
    q2, q10 = np.percentile(amax, 50), np.percentile(amax, 90)
    dn_q2, dn_q10, dn_97 = float(rating(q2)), float(rating(q10)), float(rating(4320))
    print(f"above dam: winter pool {winter_pool:.2f}, autumn p90 {autumn_p90:.2f}, 1997 {crest97_up:.2f}")
    print(f"below dam: median annual high {dn_q2:.2f} (Q {q2:.0f}), 1-in-10 {dn_q10:.2f} (Q {q10:.0f}), 1997 est {dn_97:.2f} (rmse {rmse:.2f})")

    cls = np.full(g.shape, 6, np.int8)
    up_m = np.arange(g.shape[0])[:, None] > dam
    up_m = np.broadcast_to(up_m, g.shape)
    rare = (reach(w_up, crest97_up) & up_m) | (reach(w_dn, dn_97) & ~up_m)
    occ = reach(w_dn, dn_q10) & ~up_m
    pulse = reach(w_dn, dn_q2) & ~up_m
    draw = reach(w_up, autumn_p90) & up_m
    water = (reach(w_up, winter_pool) & up_m) | (reach(w_dn, float(np.median([v for v in hh if v == v]))) & ~up_m) | w_up | w_dn
    cls[rare] = 4
    cls[occ] = 3
    cls[pulse] = 2
    cls[draw] = 1
    cls[channel] = 5
    cls[water] = 0
    for i, n in enumerate(CLASSES):
        print(f"{n:16s} {np.mean(cls == i) * 100:5.1f}% of the map, {np.sum(cls == i) * st * st / 1e4:6.1f} ha")
    np.savez_compressed("data/lockport/derived/regimes.npz", cls=cls, win=np.array(win), st=st, ground=g,
                        levels=np.array([winter_pool, autumn_p90, crest97_up, dn_q2, dn_q10, dn_97]))


if __name__ == "__main__":
    main()
