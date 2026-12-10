# funadan-engine

Sentinel-2 L2A の衛星写真から、日本の沿岸の区画（0.25度四方、boxes.json）ごとに、晴れて海が見えた回数と、写った船の点を数える道具です。

- engine.py：計算の本体（使い方は先頭の説明）
- detect.py：写真1枚から船の点を見つける
- make_boxes.py：区画の一覧 boxes.json を作る（陸地は Natural Earth）
- 衛星写真：Contains modified Copernicus Sentinel data（Earth Search の公開データ）

このリポジトリのコードの利用・複製・改変は許可していません（ライセンスなし）。
