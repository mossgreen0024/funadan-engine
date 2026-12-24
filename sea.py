"""Copernicus Marine の公開の置き場（ARCO の Zarr）と NOAA の風の予報（GFS）から、日本のまわりの海の予報と衛星の値を取り、1度四方ごとの JSON にする。
登録した利用者として使う（規約：https://marine.copernicus.eu/user-corner/service-commitments-and-licence）。この置き場は読むのに鍵が要らない。

  python sea.py run --out DIR   … DIR/E{経度}N{緯度}.json を作る（R2_BUCKET があれば R2 の own/cop/ にも置く。毎日 .github/workflows/sea.yml が動かす）
船団マップのページ（funadan-app の app/_own.js）が、Worker の /api/cur/ を通して読む。

使うデータ（出典：Generated using E.U. Copernicus Marine Service Information）
  海流：GLOBAL_ANALYSISFORECAST_PHY_001_024（doi:10.48670/moi-00016）の cmems_mod_glo_phy_anfc_merged-uv_PT1H-i の utotal・vtotal
        （海面の流れ。海流・潮・波の寄与の和。1時間ごと、1/12度）
  深さごとの水温：同じ商品の cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m の thetao（1日の平均。深さ0〜約300mの段）
  海底の水温：同じ商品の cmems_mod_glo_phy_anfc_0.083deg_P1D-m の tob
  プランクトン：OCEANCOLOUR_GLO_BGC_L4_NRT_009_102（doi:10.48670/moi-00279）の cmems_obs-oc_glo_bgc-plankton_nrt_l4-gapfree-multi-4km_P1D の CHL
        （雲の所も埋めた毎日の値、1/24度）
  波：GLOBAL_ANALYSISFORECAST_WAV_001_027（doi:10.48670/moi-00017）の cmems_mod_glo_wav_anfc_0.083deg_PT3H-i の VHM0（有義波高）・VMDR（波の来る向き）・VTPK（周期）。3時間ごと、1/12度
  風：NOAA の GFS（米国政府の公開のデータ。https://registry.opendata.aws/noaa-gfs-bdp-pds/ ）の高さ10mの風（UGRD・VGRD）。3時間ごと、1/4度
形（1つの区画）：{ver:1, t0:はじめの時刻(ms。日本の時刻の今日0時), dt:3600000, nt, la0, lo0, d:1/12, nla, nlo,
       u:[cm/s…], v:[…]（時刻→緯度（南から）→経度の順。陸は null）, z:[深さ(m)…], T:[℃×10…]（深さ→緯度→経度）, B:[海底の℃×10…], td:"水温の日",
       c:{la0, lo0, d:1/24, nla, nlo, v:[mg/m³×100…], day:"プランクトンの日"},
       w:{dt:3時間, nt, h:[m×10…], d:[波の来る向き（度）…], p:[秒×10…]}（t0・格子は海流と同じ。時刻→緯度→経度の順）,
       g:{dt:3時間, nt, la0, lo0, d:1/4, nla, nlo, u:[m/s×10…], v:[…], run:"いちばん新しい予報の時刻"}}
  波か風が取れなかった回は、w か g を入れない（海流などは、いつもどおり置く）
"""
import argparse, concurrent.futures as cf, datetime as dt, json, math, os, sys, time, urllib.request
import numpy as np
from numcodecs import Blosc

S3 = "https://s3.waw3-1.cloudferro.com/"
DS = {
    "uv": S3 + "mdl-arco-time-015/arco/GLOBAL_ANALYSISFORECAST_PHY_001_024/cmems_mod_glo_phy_anfc_merged-uv_PT1H-i_202211/timeChunked.zarr",
    "th": S3 + "mdl-arco-time-012/arco/GLOBAL_ANALYSISFORECAST_PHY_001_024/cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m_202406/timeChunked.zarr",
    "tb": S3 + "mdl-arco-time-013/arco/GLOBAL_ANALYSISFORECAST_PHY_001_024/cmems_mod_glo_phy_anfc_0.083deg_P1D-m_202406/timeChunked.zarr",
    "wv": S3 + "mdl-arco-time-015/arco/GLOBAL_ANALYSISFORECAST_WAV_001_027/cmems_mod_glo_wav_anfc_0.083deg_PT3H-i_202411/timeChunked.zarr",
    "ch": S3 + "mdl-arco-time-044/arco/OCEANCOLOUR_GLO_BGC_L4_NRT_009_102/cmems_obs-oc_glo_bgc-plankton_nrt_l4-gapfree-multi-4km_P1D_202311/timeChunked.zarr",
}
X0, X1, Y0, Y1 = 122, 154, 20, 46   # 区画の範囲（worker の curBoxOk と同じ）
HOURS = 73                           # 今日0時から3日分と1時間（魚ポイントの「あさって」の夕方まで）
ZMAX = 320                           # 深さごとの水温は、この深さまでの段
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
STEPS = 25                           # 波と風：今日0時から3時間ごとに3日分
JST = dt.timezone(dt.timedelta(hours=9))


def get(u, tries=4, rng=None):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "funadan-sea", **({"Range": "bytes=%d-%d" % rng} if rng else {})}), timeout=120) as r:
                return r.read()
        except Exception:
            if i == tries - 1: raise
            time.sleep(3 * (i + 1))


class Arr:
    """Zarr（v2）の1つの変数。必要なかたまりだけ取ってほどく"""
    def __init__(self, base, meta, name):
        self.u, self.a, self.z = base + "/" + name, meta[name + "/.zarray"], meta[name + "/.zattrs"]
        self.shape, self.ch, self.dt = self.a["shape"], self.a["chunks"], np.dtype(self.a["dtype"])
        self.fill = self.a.get("fill_value"); self.fill = float(self.fill) if isinstance(self.fill, str) else self.fill; self.codec = Blosc(**{k: v for k, v in self.a["compressor"].items() if k != "id"}) if self.a["compressor"] else None
        self.sep = self.a.get("dimension_separator", ".")

    def chunk(self, idx):
        try: b = get(self.u + "/" + self.sep.join(map(str, idx)))
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return np.full(self.ch, np.nan)   # 置かれていないかたまり＝全部が空の値
            raise
        x = np.frombuffer(self.codec.decode(b) if self.codec else b, dtype=self.dt).reshape(self.ch).astype("f8")
        if self.fill is not None and np.isfinite(self.fill): x[np.isclose(x, self.fill, rtol=1e-6)] = np.nan
        return x * self.z.get("scale_factor", 1) + self.z.get("add_offset", 0)   # 波は、100倍した整数で置いてある

    def read(self, sel):
        """sel：次元ごとに (始め, 終わり) の範囲。返すのは numpy の配列"""
        rngs = [range(s // c, (e - 1) // c + 1) for (s, e), c in zip(sel, self.ch)]
        out = np.full([e - s for s, e in sel], np.nan)
        jobs = {}
        def all_idx(k=0, pre=()):
            if k == len(rngs): yield pre; return
            for i in rngs[k]: yield from all_idx(k + 1, pre + (i,))
        with cf.ThreadPoolExecutor(8) as ex:
            for idx in all_idx(): jobs[ex.submit(self.chunk, idx)] = idx
            for f in cf.as_completed(jobs):
                idx, x = jobs[f], f.result(); src, dst = [], []
                for (s, e), c, i in zip(sel, self.ch, idx):
                    a, b = max(s, i * c), min(e, (i + 1) * c); src.append(slice(a - i * c, b - i * c)); dst.append(slice(a - s, b - s))
                out[tuple(dst)] = x[tuple(src)]
        return out


class Ds:
    def __init__(self, key):
        self.base = DS[key]; self.meta = json.loads(get(self.base + "/.zmetadata"))["metadata"]
    def var(self, n): return Arr(self.base, self.meta, n)
    def coord(self, n):
        a = self.var(n); return a.read([(0, a.shape[0])])


def times(ds):
    t = ds.coord("time"); u = ds.meta["time/.zattrs"]["units"]; unit, _, since = u.partition(" since ")
    t0 = dt.datetime.fromisoformat(since.strip().replace(" ", "T").split(".")[0]).replace(tzinfo=dt.timezone.utc).timestamp() * 1000
    return t0 + t * {"hours": 36e5, "days": 864e5, "seconds": 1e3}[unit]


def span(c, lo, hi):
    """座標 c（昇順）の中で lo〜hi を覆う番号の範囲（両はしに1つ余分）"""
    i0 = max(0, int(np.searchsorted(c, lo)) - 1); i1 = min(len(c), int(np.searchsorted(c, hi, side="right")) + 1); return i0, i1


def waves(T0, la, lo, i0, i1, j0, j1):
    """波：[高さ, 来る向き, 周期]。格子は海流と同じ"""
    w = Ds("wv"); wla, wlo, tm = w.coord("latitude"), w.coord("longitude"), times(w); k = int(np.argmin(abs(tm - T0)))
    a0, b0 = int(np.argmin(abs(wla - la[i0]))), int(np.argmin(abs(wlo - lo[j0])))
    if not (np.allclose(wla[a0:a0 + i1 - i0], la[i0:i1], atol=1e-3) and np.allclose(wlo[b0:b0 + j1 - j0], lo[j0:j1], atol=1e-3)): raise ValueError("波の格子が海流と違う")
    if abs(tm[k] - T0) > 6e4 or k + STEPS > len(tm) or abs(tm[k + 1] - tm[k] - 108e5) > 6e4: raise ValueError("波の時刻がそろわない")
    return [w.var(n).read([(k, k + STEPS), (a0, a0 + i1 - i0), (b0, b0 + j1 - j0)]) for n in ("VHM0", "VMDR", "VTPK")]


def winds(T0):
    """風：(緯度（南から）, 経度, u, v, いちばん新しい予報の時刻)。時刻ごとに、置かれている中でいちばん新しい予報を使う"""
    from rasterio.io import MemoryFile
    now = dt.datetime.now(dt.timezone.utc); c0 = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    base = lambda c, h: f"{GFS}gfs.{c:%Y%m%d}/{c:%H}/atmos/gfs.t{c:%H}z.pgrb2.0p25.f{h:03d}"
    def there(c):   # おしまいの時刻の分まで置かれている回だけを使う
        try: get(base(c, int((T0 / 1000 + (STEPS - 1) * 10800 - c.timestamp()) // 3600)) + ".idx", 2); return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return False
            raise
    cs = [c for c in (c0 - dt.timedelta(hours=6 * i) for i in range(6)) if there(c)]
    if not cs: raise ValueError("風の予報が置かれていない")
    def step(k):
        t = T0 / 1000 + k * 10800; c = next((c for c in cs if c.timestamp() <= t), None)
        if c is None: raise ValueError("風の時刻がそろわない")
        u = base(c, int(round((t - c.timestamp()) / 3600))); ix = [l.split(":") for l in get(u + ".idx").decode().splitlines()]; o = []
        for n in ("UGRD", "VGRD"):
            i = next(i for i, f in enumerate(ix) if f[3] == n and f[4] == "10 m above ground")
            with MemoryFile(get(u, rng=(int(ix[i][1]), int(ix[i + 1][1]) - 1)), ext=".grib2") as m, m.open() as d:
                if d.tags(1).get("GRIB_ELEMENT") != n or int(d.tags(1)["GRIB_VALID_TIME"].split()[0]) != t: raise ValueError("風の中身が違う")
                r0, q0 = d.index(X0 - .25, Y1 + .25); r1, q1 = d.index(X1 + .25, Y0 - .25)
                o.append(d.read(1)[r0:r1 + 1, q0:q1 + 1][::-1].astype("f8")); x, y = d.xy(r1, q0)
        return o[0], o[1], (y, x)
    with cf.ThreadPoolExecutor(6) as ex: R = list(ex.map(step, range(STEPS)))
    U, V = np.stack([r[0] for r in R]), np.stack([r[1] for r in R]); la0, lo0 = R[0][2]
    return la0 + np.arange(U.shape[1]) * .25, lo0 + np.arange(U.shape[2]) * .25, U, V, cs[0].strftime("%Y-%m-%dT%H:00Z")


def run(a):
    os.makedirs(a.out, exist_ok=True); t_start = time.time()
    now = dt.datetime.now(JST); day0 = now.replace(hour=0, minute=0, second=0, microsecond=0); T0 = day0.timestamp() * 1000
    # 海流
    uv = Ds("uv"); la, lo, tm = uv.coord("latitude"), uv.coord("longitude"), times(uv)
    i0, i1 = span(la, Y0, Y1); j0, j1 = span(lo, X0, X1); k0 = int(np.argmin(abs(tm - T0)))
    if abs(tm[k0] - T0) > 6e4 or k0 + HOURS > len(tm): sys.exit("海流の時刻がそろわない")
    U = uv.var("utotal").read([(k0, k0 + HOURS), (0, 1), (i0, i1), (j0, j1)])[:, 0]
    V = uv.var("vtotal").read([(k0, k0 + HOURS), (0, 1), (i0, i1), (j0, j1)])[:, 0]
    print("海流", U.shape, "陸の割合 %.2f" % np.isnan(U[0]).mean(), round(time.time() - t_start), "秒", flush=True)
    # 深さごとの水温（今日の日の平均）と海底の水温
    th = Ds("th"); tt = times(th); zz = th.coord("elevation"); d = day0.date()
    kt = [k for k, v in enumerate(tt) if dt.datetime.fromtimestamp(v / 1000, dt.timezone.utc).date() == d]
    if not kt: sys.exit("今日の水温が無い")
    kt = kt[0]; zi = sorted([k for k, z in enumerate(zz) if abs(z) <= ZMAX], key=lambda k: abs(zz[k])); la2, lo2 = th.coord("latitude"), th.coord("longitude")
    if not (np.allclose(la2[i0:i1], la[i0:i1]) and np.allclose(lo2[j0:j1], lo[j0:j1])): sys.exit("水温の格子が海流と違う")
    Tz = th.var("thetao").read([(kt, kt + 1), (min(zi), max(zi) + 1), (i0, i1), (j0, j1)])[0][[k - min(zi) for k in zi]]   # 浅い順に並べ直す
    tb = Ds("tb"); ktb = int(np.argmin(abs(times(tb) - tt[kt])))
    B = tb.var("tob").read([(ktb, ktb + 1), (i0, i1), (j0, j1)])[0]
    print("水温", Tz.shape, "深さ", [round(abs(float(z)), 1) for z in zz[zi]][:6], "…", round(abs(float(zz[zi[-1]]))), "m", round(time.time() - t_start), "秒", flush=True)
    # プランクトン（いちばん新しい日）
    ch = Ds("ch"); cla, clo, ct = ch.coord("latitude"), ch.coord("longitude"), times(ch)
    flip = cla[0] > cla[-1]; cla_s = cla[::-1] if flip else cla
    ci0, ci1 = span(cla_s, Y0, Y1); cj0, cj1 = span(clo, X0, X1)
    if flip: r0, r1 = len(cla) - ci1, len(cla) - ci0
    else: r0, r1 = ci0, ci1
    C = None
    for kc in range(len(ct) - 1, len(ct) - 6, -1):
        x = ch.var("CHL").read([(kc, kc + 1), (r0, r1), (cj0, cj1)])[0]
        if np.isfinite(x).mean() > .2: C = x[::-1] if flip else x; cday = dt.datetime.fromtimestamp(ct[kc] / 1000, dt.timezone.utc).date().isoformat(); break
    if C is None: sys.exit("プランクトンの値が無い")
    cla_r = cla_s[ci0:ci1]
    print("プランクトン", C.shape, cday, round(time.time() - t_start), "秒", flush=True)
    # 波と風：取れなくても、ほかの値は置く
    W = G = None
    try:
        W = waves(T0, la, lo, i0, i1, j0, j1)
        if not (0 <= np.nanmin(W[0]) and 1 < np.nanmax(W[0]) < 30 and np.nanmax(W[1]) <= 360.5 and np.nanmax(W[2]) < 40): W = None; raise ValueError("波の値がおかしい")
        print("波", W[0].shape, "いちばん高い所 %.1fm" % np.nanmax(W[0]), round(time.time() - t_start), "秒", flush=True)
    except Exception as e: print("::warning::波が取れなかった", type(e).__name__, str(e)[:200], flush=True)
    try:
        G = winds(T0)
        if not 5 < np.hypot(G[2], G[3]).max() < 100: G = None; raise ValueError("風の値がおかしい")
        print("風", G[2].shape, G[4], "いちばん強い所 %.1fm/s" % np.hypot(G[2], G[3]).max(), round(time.time() - t_start), "秒", flush=True)
    except Exception as e: print("::warning::風が取れなかった", type(e).__name__, str(e)[:200], flush=True)
    # 区画ごとに書く
    q = lambda x, k: [None if not np.isfinite(v) or abs(v) > 1e3 else int(round(v * k)) for v in np.ravel(x)]
    LA, LO = la[i0:i1], lo[j0:j1]; n = 0; put = r2()
    for X in range(X0, X1):
        for Y in range(Y0, Y1):
            a_, b_ = span(LA, Y, Y + 1); c_, d_ = span(LO, X, X + 1)
            u = U[:, a_:b_, c_:d_]
            if np.isnan(u[0]).all(): continue
            e_, f_ = span(cla_r, Y, Y + 1); g_, h_ = span(clo[cj0:cj1], X, X + 1)
            o = {"ver": 1, "t0": int(T0), "dt": 3600000, "nt": HOURS, "la0": round(float(LA[a_]), 5), "lo0": round(float(LO[c_]), 5), "d": 1 / 12,
                 "nla": b_ - a_, "nlo": d_ - c_, "u": q(u, 100), "v": q(V[:, a_:b_, c_:d_], 100),
                 "z": [round(abs(float(z)), 1) for z in zz[zi]], "T": q(Tz[:, a_:b_, c_:d_], 10), "B": q(B[a_:b_, c_:d_], 10), "td": d.isoformat(),
                 "c": {"la0": round(float(cla_r[e_]), 5), "lo0": round(float(clo[cj0 + g_]), 5), "d": 1 / 24, "nla": f_ - e_, "nlo": h_ - g_, "v": q(C[e_:f_, g_:h_], 100), "day": cday}}
            if W: o["w"] = {"dt": 10800000, "nt": STEPS, **{k: q(x[:, a_:b_, c_:d_], m) for k, x, m in (("h", W[0], 10), ("d", W[1], 1), ("p", W[2], 10))}}
            if G:
                s_, t_ = span(G[0], Y, Y + 1); v_, w_ = span(G[1], X, X + 1)
                o["g"] = {"dt": 10800000, "nt": STEPS, "la0": round(float(G[0][s_]), 5), "lo0": round(float(G[1][v_]), 5), "d": .25, "nla": t_ - s_, "nlo": w_ - v_, "u": q(G[2][:, s_:t_, v_:w_], 10), "v": q(G[3][:, s_:t_, v_:w_], 10), "run": G[4]}
            body = json.dumps(o, separators=(",", ":")); open(os.path.join(a.out, f"E{X}N{Y}.json"), "w").write(body); n += 1
            if put: put(f"own/cop/E{X}N{Y}.json", body)
    print("区画", n, "合計", round(time.time() - t_start), "秒", flush=True)


def r2():
    """R2（S3 互換）。R2_BUCKET があるときだけ。鍵は boto3 が標準の環境変数から自分で読む（このコードでは読まない）"""
    if not os.environ.get("R2_BUCKET"): return None
    import boto3
    c, b = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto"), os.environ["R2_BUCKET"]
    return lambda k, body: c.put_object(Bucket=b, Key=k, Body=body.encode(), ContentType="application/json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("--out", required=True)
    run(ap.parse_args())
