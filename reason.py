"""只接受像素和规范中文句子。标签 1 为冲突，0 为一致。"""
import re
from itertools import product
from statistics import median
import numpy as np

PALETTE = {"红": (201,48,60), "蓝": (41,97,198),
           "绿": (36,154,97), "黄": (231,175,29)}
ENTITY = r"([红蓝绿黄]色(?:圆形|方块))"
REL = r"([左右上下])"
PATTERN = re.compile("存在一个"+ENTITY+"和一个"+ENTITY+"，前者在"+ENTITY+
                     "的"+REL+"方，后者在"+ENTITY+"的"+REL+"方，且前者在后者的"+REL+"方。")
METHODS = ["edge","bind_A","bind_B","joint_area","joint_corner","corrected"]


def center_from_tip(mask, x, y):
    """短轴的一端只有一个前景像素、另一端更宽时，从尖端沿短轴移动半径。"""
    h,w=mask.shape
    if h==w:
        return x,y
    m=mask if h<w else mask.T
    start,end=int(m[0].sum()),int(m[-1].sum())
    delta=(max(h,w)-min(h,w))/2
    if start==1 and end>1:
        step=delta
    elif end==1 and start>1:
        step=-delta
    else:
        step=0
    return (x,y+step) if h<w else (x+step,y)


def parse(sentence):
    match = PATTERN.fullmatch(sentence)
    if not match:
        raise ValueError("本程序只支持 README 指定的句型")
    a,b,c,r,d,s,t=match.groups()
    return (a,b,c,d),(r,s,t)


def components(rgb):
    """从浅色背景中提取四连通区。用颜色原型定颜色，用两种占比估计形状。"""
    mask = np.min(rgb,axis=2)<190
    height,width=mask.shape
    nodes=[]
    for y,x in zip(*np.nonzero(mask)):
        if not mask[y,x]:
            continue
        todo=[(int(y),int(x))]
        mask[y,x]=False
        points=[]
        while todo:
            i,j=todo.pop()
            points.append((i,j))
            for a,b in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if 0<=a<height and 0<=b<width and mask[a,b]:
                    mask[a,b]=False
                    todo.append((a,b))
        if len(points)<25:
            continue
        yy,xx=np.array(points).T
        top,bottom,left,right=map(int,(yy.min(),yy.max(),xx.min(),xx.max()))
        local=np.zeros((bottom-top+1,right-left+1),bool)
        local[yy-top,xx-left]=True
        k=max(1, round(min(local.shape)/4))
        patches=[local[:k,:k],local[:k,-k:],local[-k:,:k],local[-k:,-k:]]
        avg=rgb[yy,xx].mean(0)
        color=min(PALETTE,key=lambda c: np.sum((avg-PALETTE[c])**2))
        x,y=(left+right)/2,(top+bottom)/2
        cx,cy=center_from_tip(local,x,y)
        nodes.append(dict(id=len(nodes),x=x,y=y,cx=cx,cy=cy,
                          color=color, area=float(local.mean()),
                          corner=float(median(p.mean() for p in patches))))
    return nodes


def graph(nodes, feature, threshold, correct=False):
    """稠密有向场景图。两个中心可同时具有一条横向和一条纵向关系。"""
    names=[n["color"]+"色"+("方块" if n[feature]>=threshold else "圆形") for n in nodes]
    rels={w:set() for w in "左右上下"}
    for i,a in enumerate(nodes):
        for j,b in enumerate(nodes):
            for axis,words in (("x","左右"),("y","上下")):
                coord="c"+axis if correct else axis
                diff=a[coord]-b[coord]
                if diff:
                    rels[words[int(diff>0)]].add((i,j))
    return names,rels


def decide(scene, sentence, mode):
    if mode not in METHODS:
        raise ValueError(mode)
    names,edges=scene
    entities,(r,s,t)=parse(sentence)
    A,B,C,D=([i for i,e in enumerate(names) if e==word] for word in entities)
    U=[a for a in A if any((a,c) in edges[r] for c in C)]
    V=[b for b in B if any((b,d) in edges[s] for d in D)]
    # 不绑定的一端放宽至全部同名节点，但保留两条限定关系的存在性要求。
    left=A if mode in ("edge","bind_B") else U
    right=B if mode in ("edge","bind_A") else V
    witnesses=[(a,b) for a,b in product(left,right) if (a,b) in edges[t]]
    reason="no_A" if not U else "no_B" if not V else "direction" if not witnesses else "match"
    return int(reason!="match"),dict(U=U,V=V,target=witnesses,reason=reason)

