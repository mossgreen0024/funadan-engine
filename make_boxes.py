"""日本の沿岸の区画（0.25度四方）の一覧 boxes.json を作る。

使い方：python make_boxes.py 陸地のGeoJSON
  陸地のデータは Natural Earth の ne_10m_land.geojson（public domain）。
選ぶ区画：日本の陸地（区画の0.5%＝約3平方km 以上）がある区画とそのまわり1区画のうち、海が3%以上あるもの。

使い方（小さな離島を足す）：python make_boxes.py islands land_polygons.shp
  上の選び方では、陸が0.5%に届かない離島（沖の島・男女群島・銭洲など）のまわりが抜けるので、今の boxes.json に足す。
  陸地のデータは OpenStreetMap の https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip （(c) OpenStreetMap contributors, ODbL）。shapely と pyshp が要る。
  足す区画：日本の陸地が ISLAND 平方km 以上ある区画とそのまわり1区画のうち、海が3%以上あるもの。SKIP の範囲は足さない。
区画の名前は「経度×4_緯度×4」（左下の角。例：520_134 は東経130.0度・北緯33.5度から0.25度四方）。
"""
import json, sys
import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from scipy.ndimage import binary_dilation

RES, W0, E0, S0, N0 = 0.01, 122.75, 149.0, 24.0, 45.75
# 日本以外の陸地（朝鮮半島・大陸・サハリン・台湾）を外す範囲
ISLAND = 0.003   # 平方km（約50m四方の岩まで）
SKIP = [(570, 620, 0, 83), (540, 550, 0, 84), (0, 492, 110, 999), (493, 499, 102, 104), (521, 527, 148, 151)]   # 足さない範囲（経度×4 の始め・終わり、緯度×4 の始め・終わり）
OTHER = [("lon<", 129.0, "lat>", 33.4), ("lon<", 129.8, "lat>", 34.8), ("lon<", 131.0, "lat>", 38.0),
         ("lon<", 139.2, "lat>", 42.0)]


def main(path):
    G = json.load(open(path))
    w = int(round((E0 - W0) / RES)); h = int(round((N0 - S0) / RES))
    land = features.rasterize(((f["geometry"], 1) for f in G["features"]), out_shape=(h, w),
                              transform=from_origin(W0, N0, RES, RES), dtype="uint8") == 1
    lon = W0 + (np.arange(w) + .5) * RES; lat = N0 - (np.arange(h) + .5) * RES
    LO, LA = np.meshgrid(lon, lat)
    other = (LA > 45.6) | (LO > 149.0) | (LO < 122.9)
    for _, x, _, y in OTHER:
        other |= (LO < x) & (LA > y)
    jp = land & ~other
    n = 25; H, Wb = h // n, w // n
    jl = jp.reshape(H, n, Wb, n).mean((1, 3)); sea = 1 - land.reshape(H, n, Wb, n).mean((1, 3))
    sel = binary_dilation(jl > 0.005, np.ones((3, 3))) & (sea >= 0.03)
    out = []
    for r, c in zip(*np.nonzero(sel)):
        lo0 = W0 + c * 0.25; la0 = N0 - (r + 1) * 0.25
        out.append(f"{int(round(lo0 * 4))}_{int(round(la0 * 4))}")
    out.sort()
    json.dump(out, open("boxes.json", "w"), indent=0)
    print(len(out), "boxes")


def islands(path):
    import math
    import shapefile, shapely
    from shapely.geometry import box, shape
    old = json.load(open("boxes.json")); have = set(old)
    geo = [shape(s.__geo_interface__) for s in shapefile.Reader(path).iterShapes(bbox=(W0 - .5, S0 - .5, E0 + .5, N0 + .5)) if s is not None and s.points]
    geo = [g if g.is_valid else shapely.make_valid(g) for g in geo]
    tree = shapely.STRtree(geo); memo = {}
    def land(x, y):   # 区画の中の陸の広さ（平方km）と割合
        if (x, y) not in memo:
            c = box(x / 4, y / 4, x / 4 + .25, y / 4 + .25)
            a = shapely.union_all([geo[i].intersection(c) for i in tree.query(c, predicate="intersects")]).area
            memo[x, y] = a * 111.32 ** 2 * math.cos(math.radians(y / 4 + .125)), a / .0625
        return memo[x, y]
    def out(x, y):
        lo, la = x / 4 + .125, y / 4 + .125
        return (la > 45.6 or la < S0 or lo > E0 or lo < 122.9 or any(lo < a and la > b for _, a, _, b in OTHER)
                or any(a <= x <= b and c <= y <= d for a, b, c, d in SKIP))
    add = set()
    for x in range(int(W0 * 4), int(E0 * 4)):
        for y in range(int(S0 * 4), int(N0 * 4)):
            if out(x, y) or land(x, y)[0] < ISLAND:
                continue
            add |= {(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if not out(x + i, y + j) and land(x + i, y + j)[1] <= .97}
    new = sorted({f"{x}_{y}" for x, y in add} - have)
    json.dump(sorted(have | set(new)), open("boxes.json", "w"), indent=0)
    print(len(new), "boxes added:", ",".join(new))


if __name__ == "__main__":
    islands(sys.argv[2]) if sys.argv[1] == "islands" else main(sys.argv[1])
