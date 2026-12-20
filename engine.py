"""衛星写真（Sentinel-2 L2A）から、区画ごとに「見えた回数」と「船の点」を足し込む。

使い方：
  python engine.py run --state 置き場 --start 2023-12-01 --end 2026-12-10 [--boxes 520_134,521_135] [--shard 0/20] [--workers 4] [--minutes 330]
  （--start last は、区画ごとに、最後に済んだ撮影の日の15日前から。何日止まっても、次の回が続きから取る）
  python engine.py export --state 置き場 --out 出力先

区画（boxes.json）は0.25度四方。区画の中を0.0025度のマス（100×100）に分け、暦の月ごとに次を数える。
  obs：晴れて海が見えた回数　det：写った船の数　hit：船が1隻以上写った回数（固定物の見分けに使う）
同じ日・同じ衛星の写真が区画の中で重なったら、マスごとに先に見た写真だけを数える。
置き場には区画ごとに 名前.npz（数）・名前.pts（船の点：日付,経度,緯度）・名前.done（済んだ撮影）を置く。
衛星写真は読んだら捨て、残すのはこの3つだけ。ログには件数と時間だけを出す（場所ごとの数は出さない）。
"""
import argparse, datetime, json, os, sys, time
from collections import defaultdict
import numpy as np

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
HERE = os.path.dirname(os.path.abspath(__file__))
STAC = "https://earth-search.aws.element84.com/v1"
N = 100            # 区画の1辺のマスの数
D = 0.25 / N       # マスの大きさ（度）
STEP = 5           # 見えたかを見る画素の間引き（10m×5＝50m ごと）
BACK = 15          # --start last で、最後に済んだ日から戻る日数
PRE = os.environ.get("R2_PREFIX", "")   # R2 の中の置き場。空は前の見分け方、v2/ は船を1つずつ見る見分け方（detect の strict）。混ざらないよう、数も一覧も別に置く
if PRE not in ("", "v2/"):
    sys.exit("R2_PREFIX は空か v2/")
MAD_MAX, OBS_MIN, DENS_MAX = 12, 100, 2.0   # 白波・雲の日を外す（区画×写真ごと）


def r2():
    """Cloudflare R2（S3 互換）。R2_BUCKET と R2_ENDPOINT があるときだけ使う。
    鍵は boto3 が標準の環境変数から自分で読む（GitHub の Secrets から渡す。このコードでは読まない）。"""
    if not os.environ.get("R2_BUCKET"):
        return None, None
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto"), os.environ["R2_BUCKET"]


def r2_get(c, bucket, key, path):
    try:
        c.download_file(bucket, key, path); return True
    except Exception as ex:
        if "404" in str(ex) or "NoSuchKey" in str(ex) or "Not Found" in str(ex):
            return False
        raise


def box_bounds(name):
    x, y = map(int, name.split("_"))
    return x / 4, y / 4, x / 4 + 0.25, y / 4 + 0.25


def search(name, start, end):
    from pystac_client import Client
    c = Client.open(STAC)
    out = []
    for it in c.search(collections=["sentinel-2-l2a"], bbox=list(box_bounds(name)), datetime=f"{start}/{end}",
                       query={"eo:cloud_cover": {"lt": 70}}).items():
        out.append(dict(id=it.id, date=it.datetime.strftime("%Y-%m-%d"), platform=it.properties.get("platform", ""),
                        **{k: it.assets[k].href for k in ("red", "nir", "scl") if k in it.assets}))   # 一覧に色のファイルが欠けた写真がある。one() で読めなかった写真（err）として扱う
    return out


def one(it, name):
    """写真1枚×区画1つ。返すのは見えたマスの番号・船の点（経度,緯度）・ざらつき。使えないときは理由。"""
    import rasterio
    from rasterio.windows import from_bounds, Window, bounds as wbounds
    from rasterio.warp import transform_bounds
    from rasterio.enums import Resampling
    from pyproj import Transformer
    sys.path.insert(0, HERE)
    from detect import detect
    lo0, la0, lo1, la1 = box_bounds(name)
    try:
        with rasterio.open(it["scl"]) as ds:
            b = transform_bounds("EPSG:4326", ds.crs, lo0, la0, lo1, la1)
            try:
                w = from_bounds(*b, ds.transform).intersection(Window(0, 0, ds.width, ds.height))
            except Exception:
                return dict(skip="outside")
            scl20 = ds.read(1, window=w)
            if scl20.size == 0 or (scl20 == 6).mean() < 0.01:
                return dict(skip="no water")
        with rasterio.open(it["nir"]) as ds:
            w = from_bounds(*b, ds.transform).intersection(Window(0, 0, ds.width, ds.height)).round_offsets().round_lengths()
            nir = ds.read(1, window=w); tr = ds.window_transform(w); wb = wbounds(w, ds.transform); crs = ds.crs
        bands = {"nir": nir}
        for k, key in (("red", "red"),):
            with rasterio.open(it[key]) as ds:
                bands[k] = ds.read(1, window=w)
        with rasterio.open(it["scl"]) as ds:
            bands["scl"] = ds.read(1, window=from_bounds(*wb, ds.transform), out_shape=nir.shape, resampling=Resampling.nearest)
        clear, pts, st = detect(bands, strict=PRE == "v2/")
        if st["mad"] > MAD_MAX:
            return dict(skip="rough")
        T = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        H, W = clear.shape
        ys, xs = np.mgrid[STEP // 2:H:STEP, STEP // 2:W:STEP]
        lon, lat = T.transform(tr.c + (xs + .5) * tr.a, tr.f + (ys + .5) * tr.e)
        ci = np.floor((lon - lo0) / D).astype(int); cj = np.floor((lat - la0) / D).astype(int)
        ok = (ci >= 0) & (ci < N) & (cj >= 0) & (cj < N)
        k = (cj * N + ci)[ok]; cl = clear[ys, xs][ok]
        tot = np.bincount(k, minlength=N * N); clr = np.bincount(k, weights=cl, minlength=N * N)
        seen = np.nonzero((tot > 0) & (clr / np.maximum(tot, 1) >= 0.7))[0]
        if len(seen) < OBS_MIN:
            return dict(skip="cloudy")
        P = []
        if len(pts):
            plon, plat = T.transform(tr.c + (pts[:, 1] + .5) * tr.a, tr.f + (pts[:, 0] + .5) * tr.e)
            for a, c in zip(plon, plat):
                i, j = int((a - lo0) // D), int((c - la0) // D)
                if 0 <= i < N and 0 <= j < N:
                    P.append((j * N + i, round(float(a), 5), round(float(c), 5)))
        area = len(seen) * (D * 111.32) ** 2 * np.cos(np.radians((la0 + la1) / 2))
        if len(P) / area > DENS_MAX:
            return dict(skip="dense")
        return dict(seen=seen.tolist(), pts=P)
    except Exception as ex:
        return dict(err=type(ex).__name__ + ": " + str(ex)[:150])


class State:
    def __init__(self, root, name):
        self.p = os.path.join(root, name)
        if os.path.exists(self.p + ".npz"):
            z = np.load(self.p + ".npz"); self.obs, self.det, self.hit = z["obs"], z["det"], z["hit"]
        else:
            self.obs, self.det, self.hit = (np.zeros((12, N * N), np.uint16) for _ in range(3))
        self.done = set(open(self.p + ".done").read().split()) if os.path.exists(self.p + ".done") else set()

    def add(self, key, month, results):
        """1つの撮影（日付・衛星）の写真たちを足し込む。重なったマスは先に見た写真だけ。"""
        seen = set(); cnt = defaultdict(int); pts = []
        for r in results:
            mine = set(r["seen"]) - seen; seen |= mine
            for k, a, c in r["pts"]:
                if k in mine:
                    cnt[k] += 1; pts.append((a, c))
        m = month - 1
        if seen:
            s = np.fromiter(seen, int); self.obs[m, s] += 1
        for k, v in cnt.items():
            self.det[m, k] += v; self.hit[m, k] += 1
        if pts:
            with open(self.p + ".pts", "a") as f:
                f.writelines(f"{key[:10]},{a},{c}\n" for a, c in pts)
        np.savez_compressed(self.p + ".tmp.npz", obs=self.obs, det=self.det, hit=self.hit)
        os.replace(self.p + ".tmp.npz", self.p + ".npz")
        with open(self.p + ".done", "a") as f:
            f.write(key + "\n")
        self.done.add(key)


def start_of(done, end):
    """--start last の始めの日：最後に済んだ撮影の日の BACK 日前（遅れて公開される写真と、読めずに残った撮影を拾うため）。済みが無い区画は end の BACK 日前。"""
    last = min(max((k[:10] for k in done), default=end), end)
    return (datetime.date.fromisoformat(last) - datetime.timedelta(days=BACK)).isoformat()


def run_box(args):
    name, root, start, end, deadline = args
    t0 = time.time()
    c, bucket = r2()
    if c:
        for ext in (".npz", ".pts", ".done"):
            r2_get(c, bucket, PRE + f"state/{name}{ext}", os.path.join(root, name + ext))
    st = State(root, name)
    if start == "last":
        start = start_of(st.done, end)
    try:
        return _run_box(name, st, start, end, deadline, t0)
    finally:
        if c:
            for ext in (".npz", ".pts", ".done"):
                f = os.path.join(root, name + ext)
                if os.path.exists(f):
                    c.upload_file(f, bucket, PRE + f"state/{name}{ext}")


def _run_box(name, st, start, end, deadline, t0):
    n_img = n_pass = n_err = 0
    items = search(name, start, end)
    passes = defaultdict(list)
    for it in items:
        passes[f"{it['date']}_{it['platform']}"].append(it)
    for key in sorted(passes):
        if key in st.done:
            continue
        if time.time() > deadline:
            return dict(box=name, stopped=True, imgs=n_img, passes=n_pass, errs=n_err, sec=round(time.time() - t0))
        rs = []; errs_here = 0
        for it in sorted(passes[key], key=lambda x: x["id"]):
            r = one(it, name); n_img += 1
            if "err" in r:
                n_err += 1; errs_here += 1; print("err", it["id"][:24], r["err"][:80], flush=True)
            elif "seen" in r:
                rs.append(r)
        if errs_here:
            continue   # 読めなかった写真がある撮影は、済みにせず次の回でやり直す
        st.add(key, int(key[5:7]), rs); n_pass += 1
    return dict(box=name, stopped=False, imgs=n_img, passes=n_pass, errs=n_err, sec=round(time.time() - t0))


def pick(a):
    boxes = json.load(open(os.path.join(HERE, "boxes.json")))
    if getattr(a, "boxes", None):   # 区画を絞る（--shard もあれば、絞った区画をさらに分ける）
        boxes = [b for b in a.boxes.split(",") if b in boxes]
    if getattr(a, "shard", None):
        i, n = map(int, a.shard.split("/")); return boxes[i::n]
    return boxes


def cmd_run(a):
    from concurrent.futures import ProcessPoolExecutor
    boxes = pick(a)
    os.makedirs(a.state, exist_ok=True)
    deadline = time.time() + a.minutes * 60
    t0 = time.time(); tot = defaultdict(int); stopped = 0
    print(len(boxes), "boxes", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_box, [(b, a.state, a.start, a.end, deadline) for b in boxes]):
            for k in ("imgs", "passes", "errs"):
                tot[k] += r[k]
            stopped += r["stopped"]
            print(f"box done: imgs={r['imgs']} passes={r['passes']} errs={r['errs']} sec={r['sec']}", flush=True)
    sec = time.time() - t0
    print(f"total: boxes={len(boxes)} imgs={tot['imgs']} passes={tot['passes']} errs={tot['errs']} stopped={stopped} "
          f"min={sec / 60:.1f} sec_per_img={sec * a.workers / max(tot['imgs'], 1):.1f}", flush=True)
    c, bucket = r2()
    if c and stopped:   # 時間切れで残った区画がある：続きの合図を置く
        c.put_object(Bucket=bucket, Key=PRE + f"ctl/continue/{(a.shard or 'boxes').replace('/', '-')}", Body=b"1")


def rough_days(pts, name):
    """船でないもの（白波・流氷・雲の切れ端）が一面に残った日を返す。pts は {日付: [[緯度, 経度], …]}。
    外すのは次のどちらかの日だけ（船の多い日は、ふだん船がいる所に点が集まる）。倍は、その区画のふだん（中央値）と比べた数。
      点が40個以上・8倍以上で、ふだん船がいる所に入る点が1割以下／点が150個以上・6倍以上で、ふだん船がいる所に入る点が4割以下
    ふだん船がいる所：点の多くない日のうち、3日以上かつ5%以上の日に船が写った、約1.2km四方のマス。"""
    if not pts:
        return set()
    lo0, la0, _, _ = box_bounds(name); g = D * 5
    cells = {d: [(int((p[0] - la0) / g), int((p[1] - lo0) / g)) for p in v] for d, v in pts.items()}
    med = float(np.median([len(v) for v in pts.values()]))
    calm = [d for d in pts if len(pts[d]) <= max(30, 3 * med)]
    days = defaultdict(int)
    for d in calm:
        for q in set(cells[d]):
            days[q] += 1
    need = max(3, 0.05 * len(calm))
    out = set()
    for d, v in cells.items():
        n, x, usual = len(v), len(v) / max(med, 1), sum(days[q] >= need for q in v) / len(v)
        if (n >= 40 and x >= 8 and usual <= 0.1) or (n >= 150 and x >= 6 and usual <= 0.4):
            out.add(d)
    return out


def cmd_export(a):
    """ページ用：区画ごとに paid/名前.json（月ごとの傾向・過去の点）と free/名前.json（最新の日の点）、index.json。"""
    boxes = pick(a)
    c, bucket = r2()
    if c:
        os.makedirs(a.state, exist_ok=True)
        for name in boxes:
            for ext in (".npz", ".pts", ".done"):
                r2_get(c, bucket, PRE + f"state/{name}{ext}", os.path.join(a.state, name + ext))
    os.makedirs(os.path.join(a.out, "paid"), exist_ok=True); os.makedirs(os.path.join(a.out, "free"), exist_ok=True)
    index = {}
    for name in boxes:
        p = os.path.join(a.state, name)
        if not os.path.exists(p + ".npz"):
            continue
        z = np.load(p + ".npz"); obs, det, hit = (z[k].astype(np.int32) for k in ("obs", "det", "hit"))
        lo0, la0, _, _ = box_bounds(name)
        pts = defaultdict(list)
        if os.path.exists(p + ".pts"):
            for l in open(p + ".pts"):
                d, x, y = l.strip().split(","); pts[d].append([float(y), float(x)])
        for d in rough_days(pts, name) if PRE == "v2/" else ():   # 白波などの日は、点も数も出さない（置き場の state には残す。見えた回数は日ごとに分けていないので、そのまま）
            m = int(d[5:7]) - 1; k = [min(int((y - la0) / D), N - 1) * N + min(int((x - lo0) / D), N - 1) for y, x in pts.pop(d)]
            np.subtract.at(det[m], k, 1); hit[m, list(set(k))] -= 1
        det, hit = np.maximum(det, 0), np.maximum(hit, 0)
        O, Hh = obs.sum(0), hit.sum(0)
        fixed = (O >= 5) & (Hh >= 0.5 * O)
        det[:, fixed] = 0
        # 0.0025度のマスを2×2にまとめて0.005度（約500m）に。見えた回数は大きいほう、船は足す
        o2 = obs.reshape(12, N // 2, 2, N // 2, 2).max((2, 4)).reshape(12, -1)
        d2 = det.reshape(12, N // 2, 2, N // 2, 2).sum((2, 4)).reshape(12, -1)
        cells = [[int(k)] + o2[:, k].tolist() + d2[:, k].tolist() for k in np.nonzero(o2.sum(0))[0]]
        fx = [[round(la0 + (k // N + .5) * D, 5), round(lo0 + (k % N + .5) * D, 5)] for k in np.nonzero(fixed)[0]]
        dates = sorted(pts)
        latest = dates[-1] if dates else None
        done = open(p + ".done").read().split() if os.path.exists(p + ".done") else []
        last_seen = max((k[:10] for k in done), default=None)
        json.dump(dict(cells=cells, fixed=fx, pts={d: pts[d] for d in dates}), open(os.path.join(a.out, "paid", name + ".json"), "w"),
                  separators=(",", ":"))
        json.dump(dict(date=latest, pts=pts[latest] if latest else []), open(os.path.join(a.out, "free", name + ".json"), "w"),
                  separators=(",", ":"))
        index[name] = dict(latest=latest, updated=last_seen, passes=len(done))
    tag = ("boxes-" if getattr(a, "boxes", None) else "") + (a.shard.replace('/', '-') if a.shard else 'all')
    part = os.path.join(a.out, f"index-{tag}.json")   # 区画を絞った回は別の名前にして、全部の回の分を上書きしない
    json.dump(index, open(part, "w"), separators=(",", ":"))
    if not a.shard:
        json.dump(index, open(os.path.join(a.out, "index.json"), "w"), separators=(",", ":"))
    if c:
        for name in index:
            for kind in ("paid", "free"):
                c.upload_file(os.path.join(a.out, kind, name + ".json"), bucket, PRE + f"pub/{kind}/{name}.json",
                              ExtraArgs={"ContentType": "application/json"})
        c.upload_file(part, bucket, PRE + "pub/index-parts/" + os.path.basename(part))
    print("exported", len(index), "boxes")


def cmd_merge(a):
    """R2 の pub/index-parts/ をまとめて pub/index.json にする。"""
    c, bucket = r2()
    index = {}
    for o in c.list_objects_v2(Bucket=bucket, Prefix=PRE + "pub/index-parts/").get("Contents", []):
        for k, v in json.loads(c.get_object(Bucket=bucket, Key=o["Key"])["Body"].read()).items():
            old = index.get(k)   # 同じ区画が2つの分にあるときは、新しく撮ったほう（同じなら回数の多いほう）を使う
            if not old or (v.get("updated") or "", v.get("passes", 0)) > (old.get("updated") or "", old.get("passes", 0)):
                index[k] = v
    try:   # どの分にも無い区画は、今の一覧の行を残す（区画を絞った回が、前に絞った回の分を上書きしても、地図から消えないように）
        now = json.loads(c.get_object(Bucket=bucket, Key=PRE + "pub/index.json")["Body"].read())
    except c.exceptions.NoSuchKey:
        now = {}
    boxes = set(json.load(open(os.path.join(HERE, "boxes.json"))))
    for k, v in now.items():
        if k in boxes:
            index.setdefault(k, v)
    c.put_object(Bucket=bucket, Key=PRE + "pub/index.json", Body=json.dumps(index, separators=(",", ":")).encode(),
                 ContentType="application/json")
    print("index", len(index), "boxes")
    more = c.list_objects_v2(Bucket=bucket, Prefix=PRE + "ctl/continue/").get("Contents", [])
    for o in more:
        c.delete_object(Bucket=bucket, Key=o["Key"])
    print("continue", len(more))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"more={len(more)}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--state", required=True); r.add_argument("--start", required=True)
    r.add_argument("--end", required=True); r.add_argument("--boxes"); r.add_argument("--shard")
    r.add_argument("--workers", type=int, default=4); r.add_argument("--minutes", type=float, default=330)
    e = sp.add_parser("export"); e.add_argument("--state", required=True); e.add_argument("--out", required=True)
    e.add_argument("--boxes"); e.add_argument("--shard")
    sp.add_parser("merge")
    a = ap.parse_args()
    {"run": cmd_run, "export": cmd_export, "merge": cmd_merge}[a.cmd](a)
