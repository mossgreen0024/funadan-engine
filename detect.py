import numpy as np
from scipy import ndimage as ndi
def med15(x):
    """ndi.median_filter(x, size=15) と同じ値を速く出す（uint16 のとき）。
    skimage の median は 0〜4095 しか扱えないので、4095 ずつの段に分けて足す。
    中央値 m について clip(x,lo,lo+4095) の中央値は clip(m,lo,lo+4095) なので、段ごとの (値-lo) の和が m になる。"""
    if x.dtype != np.uint16:
        return ndi.median_filter(x.astype(np.float32), size=15)
    import warnings
    from skimage.filters import rank
    F = np.ones((15, 15), bool); p = np.pad(x, 7, mode="symmetric")   # ndi の reflect と同じ端の扱い
    out = np.zeros(x.shape, np.float32); lo = 0; top = int(x.max())
    while lo <= top:
        if lo and ndi.uniform_filter((p >= lo).astype(np.float32), size=15)[7:-7, 7:-7].max() < 113 / 225 - 1e-6:
            break   # この段に届く中央値は無い
        s = (np.clip(p, lo, lo + 4095) - lo).astype(np.uint16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out += rank.median(s, F)[7:-7, 7:-7]
        lo += 4095
    return out
def is_boat(dn,clear,lab,q,c,pk):
    """候補の1つが船らしいか。白波・波頭はまわり（1km四方）にも似た明るい粒があり、雲の切れ端は縁がにじむ。船はまわりから浮き、縁が急に落ちる。
    ratio：まわりの明るさの上位1%の値に対する倍率　edge：いちばん明るい画素の2つ隣（16画素）の、暗いほうから4分の1の値の割合"""
    y,x=int(c[0]),int(c[1]); Y,X=slice(max(0,y-50),y+51),slice(max(0,x-50),x+51)
    w=dn[Y,X]; me=lab[Y,X]==q
    v=w[clear[Y,X]&~ndi.binary_dilation(me,iterations=3)]
    ratio=pk/max(float(np.percentile(v,99)) if len(v)>500 else 99.0,20.0)
    i,j=np.unravel_index(np.where(me,w,-1e9).argmax(),w.shape)
    ring=[w[a,b] for a in range(i-2,i+3) for b in range(j-2,j+3) if max(abs(a-i),abs(b-j))==2 and 0<=a<w.shape[0] and 0<=b<w.shape[1]]
    edge=float(np.percentile(ring,25))/pk
    return (ratio>=8 and edge<=0.065) or (pk>=800 and ratio>=4 and edge<=0.25)   # 後ろは、航跡を引く船や大きい船
def detect(d, T=80, PK=110, SUM=250, BGMAX=110, K=7, strict=False):
    """strict：候補を1つずつ is_boat で見て、白波・波頭・雲の切れ端を外す"""
    nir=d["nir"].astype(np.float32); red=d["red"].astype(np.float32); scl=d["scl"]
    water=scl==6
    lab,n=ndi.label(~water)
    sizes=ndi.sum(np.ones_like(lab),lab,np.arange(1,n+1))
    smallhole=np.isin(lab,np.where(sizes<=150)[0]+1)
    sea=water|smallhole
    cloud=np.isin(scl,[3,8,9,10])&~smallhole
    bad=ndi.binary_dilation(~sea,iterations=8)|ndi.binary_dilation(cloud,iterations=40)
    bg=med15(d["nir"]); bgr=med15(d["red"])
    dn=nir-bg; dr=red-bgr
    # 背景が明るい所（もや・薄雲・濁り）を外す
    bgwide=ndi.uniform_filter(bg,size=61)
    # ざらつき（白波）の強さ
    mad=ndi.uniform_filter(np.abs(np.clip(dn,-300,300)),size=31)
    clear=sea&~bad&(bgwide<BGMAX)&(mad<25)
    cand=(dn>T)&(dr>T*0.5)&clear
    lab,n=ndi.label(cand,structure=np.ones((3,3)))
    st=dict(mad=float(np.median(mad[water])) if water.any() else 99.0)
    if n==0: return clear,np.zeros((0,3)),st
    idx=np.arange(1,n+1)
    sz=ndi.sum(cand,lab,idx); pk=ndi.maximum(dn,lab,idx); sm=ndi.sum(dn,lab,idx)
    lm=ndi.maximum(mad,lab,idx)
    cy=ndi.center_of_mass(cand,lab,idx)
    keep=(sz>=2)&(sz<=150)&(pk>=np.maximum(PK,K*lm))&(sm>=SUM)
    if strict:
        for q in np.nonzero(keep)[0]: keep[q]=is_boat(dn,clear,lab,q+1,cy[q],pk[q])
    pts=np.array([(c[0],c[1],s) for c,s,k in zip(cy,sz,keep) if k]).reshape(-1,3)
    return clear,pts,st
