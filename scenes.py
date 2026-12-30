"""生成无外部依赖数据的图文最小对。布局与标签仅供生成、评分和审计使用。"""
from pathlib import Path
import csv
import json
import random
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
COLORS = {"红": (201, 48, 60), "蓝": (41, 97, 198),
          "绿": (36, 154, 97), "黄": (231, 175, 29)}
# 独立随机序列按布局切分，两个控制组改变同名对象的个数
SPLITS = [("dev", 120, 2, 7131), ("test", 480, 2, 7132),
          ("single", 120, 1, 7133), ("triple", 120, 3, 7134),
          ("confirm", 480, 2, 8301)]
SIZE = 128
CONDITIONS = ["clean", "corner", "strip"]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def layout(rng, n):
    """各有 n 个同名的 A、B，单例 C、D 作参照。两条限定关系各筛出一个对象。"""
    while True:
        points = []
        for _ in range(300):
            x, y = rng.randint(12, 115), rng.randint(12, 115)
            if all(max(abs(x-u), abs(y-v)) >= 22 for u,v in points):
                points.append((x,y))
            if len(points) == 2*n+2:
                break
        if len(points) != 2*n+2:
            continue
        chosen, rels = [], []
        for j in range(2):
            axis = rng.randrange(2)
            sign = rng.choice([-1, 1])
            ref = points[2*n+j][axis]
            diffs = [p[axis]-ref for p in points[j*n:(j+1)*n]]
            if 0 in diffs or sum(d*sign > 0 for d in diffs) != 1:
                break
            chosen.append(j*n + next(i for i,d in enumerate(diffs) if d*sign>0))
            rels.append(("左右" if axis==0 else "上下")[int(sign>0)])
        if len(chosen)!=2:
            continue
        target_axis = rng.randrange(2)
        diff = points[chosen[0]][target_axis] - points[chosen[1]][target_axis]
        if diff:
            break
    names = [color+"色"+rng.choice(["圆形","方块"]) for color in rng.sample(list(COLORS), 4)]
    node_names = [names[0]]*n + [names[1]]*n + names[2:]
    nodes = []
    for p,name in zip(points,node_names):
        nodes.append(dict(x=p[0], y=p[1], name=name, radius=rng.randint(7,9),
                          rgb=[v+rng.randint(-17,17) for v in COLORS[name[0]]],
                          side=rng.randrange(4), cut=rng.uniform(.27,.46),
                          occlude=rng.random()<.60))
    directions = "左右" if target_axis==0 else "上下"
    claims = []
    for i,word in enumerate(directions):
        text = (f"存在一个{names[0]}和一个{names[1]}，前者在{names[2]}的{rels[0]}方，"
                f"后者在{names[3]}的{rels[1]}方，且前者在后者的{word}方。")
        claims.append(dict(text=text, conflict=int(i != int(diff>0))))
    rng.shuffle(claims)
    return dict(nodes=nodes, selected=chosen, claims=claims, gap=abs(diff))


def render(nodes, condition):
    image = np.full((SIZE,SIZE,3), 248, np.uint8)
    for a in nodes:
        r,x,y=a["radius"],a["x"],a["y"]
        v,u=np.mgrid[-r:r+1,-r:r+1]
        mask = (u*u+v*v <= r*r) if a["name"].endswith("圆形") else np.ones_like(u,bool)
        if condition != "clean" and a["occlude"]:
            k = round(a["cut"]*(2*r+1))
            side = a["side"]
            if condition=="corner":
                mask[:k,:k]=False
            elif condition=="strip":
                mask[:k,:]=False
            else:
                raise ValueError(condition)
            mask=np.rot90(mask,side)
        image[y-r:y+r+1,x-r:x+r+1][mask]=a["rgb"]
    return image


def generate():
    DATA.mkdir(exist_ok=True)
    rows, truth = [], {}
    for split,count,n,seed in SPLITS:
        rng=random.Random(seed)
        for i in range(count):
            key=f"{split}_{i:04d}"
            item=layout(rng,n)
            truth[key]=item
            for condition in CONDITIONS:
                img=DATA/condition/(key+".png")
                img.parent.mkdir(exist_ok=True)
                Image.fromarray(render(item["nodes"],condition)).save(img)
                for j,claim in enumerate(item["claims"]):
                    rows.append(dict(split=split,scene=key,view=condition,query=j,
                                     image=img.relative_to(DATA).as_posix(),**claim))
    write_csv(DATA/"pairs.csv",rows)
    (DATA/"audit.json").write_text(json.dumps(truth,ensure_ascii=False),encoding="utf-8")
    print(len(truth),"layouts,",len(rows)//2,"images,",len(rows),"image-text pairs")


if __name__=="__main__":
    generate()

