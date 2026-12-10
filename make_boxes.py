"""日本の沿岸の区画（0.25度四方）の一覧 boxes.json を作る。

使い方：python make_boxes.py 陸地のGeoJSON
  陸地のデータは Natural Earth の ne_10m_land.geojson（public domain）。
選ぶ区画：日本の陸地がある区画とそのまわり1区画のうち、海が3%以上あるもの。
区画の名前は「経度×4_緯度×4」（左下の角。例：520_134 は東経130.0度・北緯33.5度から0.25度四方）。
"""
import json, sys
import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from scipy.ndimage import binary_dilation

RES, W0, E0, S0, N0 = 0.01, 122.75, 149.0, 24.0, 45.75
# 日本以外の陸地（朝鮮半島・大陸・サハリン・台湾）を外す範囲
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


if __name__ == "__main__":
    main(sys.argv[1])
