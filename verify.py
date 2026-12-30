"""核验标签、分组、文件、汇总结果，并从磁盘图片重算一部分预测。"""
from collections import defaultdict, Counter
from itertools import product
import hashlib
import csv
import json
import re
import numpy as np
from PIL import Image
from scenes import DATA, ROOT
from reason import METHODS, components, graph, decide

OUT=ROOT/"results"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(cond,a,b):
    return {"左":a["x"]<b["x"],"右":a["x"]>b["x"],
            "上":a["y"]<b["y"],"下":a["y"]>b["y"]}[cond]


def oracle(nodes,sentence):
    # 从文本中独立提取关系，穷举四元组；不读取 selected、gap 或 claims 中的答案。
    words=re.findall(r".[色](?:圆形|方块)",sentence)
    r,s,t=re.findall(r"([左右上下])方",sentence)
    assert len(set(words))==4
    candidates=[[obj for obj in nodes if obj["name"]==word] for word in words]
    valid=[(a,b) for a,b,c,d in product(*candidates) if check(r,a,c) and check(s,b,d)]
    assert len(valid)==1
    return int(not check(t,*valid[0]))


def verify():
    truth=json.loads((DATA/"audit.json").read_text(encoding="utf8"))
    pairs=read(DATA/"pairs.csv")
    assert len(pairs)==7920 and len(truth)==1320
    clean_hash=set()
    labels={}
    for a,b in zip(pairs[::2],pairs[1::2]):
        assert a["image"]==b["image"] and a["conflict"]!=b["conflict"]
        assert sum(x!=y for x,y in zip(a["text"],b["text"]))==1
        fn=DATA/a["image"]
        with Image.open(fn) as im:
            assert im.size==(128,128)
            if a["view"]=="clean":
                clean_hash.add(hashlib.sha256(im.tobytes()).digest())
            im.load()
        for r in (a,b):
            label=oracle(truth[r["scene"]]["nodes"],r["text"])
            assert label==int(r["conflict"])
            labels[r["image"],r["query"]]=(label,r["text"])
    assert len(clean_hash)==1320
    print("Verified 1320 distinct clean layouts, 3960 PNG files and 7920 labels.")
    groups=defaultdict(list)
    records=read(OUT/"predictions.csv")
    assert len(records)==43200
    ids=set()
    for r in records:
        key=(r["image"],r["query"],r["method"])
        assert key not in ids
        ids.add(key)
        assert r["split"]!="dev" and labels[key[:2]]==(int(r["conflict"]),r["text"])
        groups[r["split"],r["view"],r["method"]].append(r)
    assert len(groups)==72
    totals=read(OUT/"summary.csv")
    assert len(totals)==72
    for item in totals:
        rows=groups[item["split"],item["view"],item["method"]]
        errors=Counter(r["scene"] for r in rows if r["prediction"]!=r["conflict"])
        assert len(rows)//2-len(errors)==int(item["pair_ok"])
        conf=Counter((r["conflict"],r["prediction"]) for r in rows)
        for field,key in zip(["tp","tn","fp","fn"],["11","00","01","10"]):
            assert int(item[field])==conf[tuple(key)]
        assert abs(float(item["accuracy"])-(1-sum(errors.values())/len(rows)))<1e-10
        assert abs(float(item["pair_accuracy"])-(1-2*len(errors)/len(rows)))<1e-10
    params=json.loads((OUT/"config.json").read_text())["thresholds"]
    sample=records[::1001]
    for row in sample:
        with Image.open(DATA/row["image"]) as im:
            nodes=components(np.array(im))
        method=row["method"]
        f="area" if method=="joint_area" else "corner"
        scene=graph(nodes,f,params[f],method=="corrected")
        assert decide(scene,row["text"],method)[0]==int(row["prediction"])
    print("Verified 43200 predictions against the manifest, 72 summary rows and",len(sample),"fresh predictions.")


if __name__=="__main__":
    verify()

