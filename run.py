"""从磁盘上的 PNG 和 CSV 运行验证集选参、测试集推理、配对区间估计。"""
import csv
from pathlib import Path
from collections import defaultdict
import json
import platform
import sys
import numpy as np
import PIL
from PIL import Image
from scenes import DATA, ROOT, write_csv, generate
from reason import components, graph, decide, METHODS

OUT=ROOT/"results"
GRID=[.50,.55,.60,.65,.70,.75,.80,.85,.90,.95]
VIEWS=["clean","corner","strip"]


def read_images(rows,split):
    groups=defaultdict(list)
    for row in rows:
        if row["split"]==split:
            groups[row["image"]].append(row)
    for fn,pair in groups.items():
        with Image.open(DATA/fn) as im:
            nodes=components(np.array(im.convert("RGB")))
        yield nodes,pair


def calibrate(dev):
    rows=[]
    thresholds={}
    for feat in ["area","corner"]:
        scores=[]
        for tau in GRID:
            ok=defaultdict(list)
            for nodes,pair in dev:
                view=pair[0]["view"]
                if view=="strip":
                    continue
                g=graph(nodes,feat,tau)
                ok[view].append(int(all(decide(g,r["text"],"joint_"+feat)[0]==int(r["conflict"]) for r in pair)))
            score=(np.mean(ok["clean"])+np.mean(ok["corner"]))/2
            rows.append(dict(feature=feat,tau=tau,clean=sum(ok["clean"]),
                             corner=sum(ok["corner"]),pair_average=score))
            scores.append(score)
        thresholds[feat]=GRID[scores.index(max(scores))]
    write_csv(OUT/"validation.csv",rows)
    return thresholds


def summary(rows):
    y=np.array([int(r["conflict"]) for r in rows])
    p=np.array([r["prediction"] for r in rows])
    tp=int(((p==1)&(y==1)).sum())
    fp=int(((p==1)&(y==0)).sum())
    fn=int(((p==0)&(y==1)).sum())
    tn=len(p)-tp-fp-fn
    paired=(y==p).reshape(-1,2).all(1)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,accuracy=float((p==y).mean()),
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),pair_ok=int(paired.sum()),
                pair_accuracy=float(paired.mean())),paired


def run():
    if not (DATA/"pairs.csv").exists():
        generate()
    OUT.mkdir(exist_ok=True)
    with (DATA/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    thresholds=calibrate(list(read_images(rows,"dev")))
    print("Thresholds",thresholds,flush=True)
    predictions,metrics,paired=[],[],[]
    cache={}
    for split in ["test","single","triple","confirm"]:
        pool=defaultdict(list)
        for nodes,pair in read_images(rows,split):
            view=pair[0]["view"]
            scenes={f:graph(nodes,f,t) for f,t in thresholds.items()}
            scenes["corrected"]=graph(nodes,"corner",thresholds["corner"],True)
            cache[pair[0]["image"]]=dict(nodes=nodes,names=scenes["corner"][0])
            for method in METHODS:
                feature={"joint_area":"area","corrected":"corrected"}.get(method,"corner")
                scene=scenes[feature]
                for row in pair:
                    pred,explain=decide(scene,row["text"],method)
                    item=dict(**row,method=method,prediction=pred,**explain)
                    pool[view,method].append(item)
                    predictions.append(item)
        for view in VIEWS:
            results={}
            for method in METHODS:
                counts,hit=summary(pool[view,method])
                results[method]=hit.astype(int)
                metrics.append(dict(split=split,view=view,method=method,**counts))
            for candidate,base in [("joint_corner",b) for b in METHODS[:4]]+[("corrected",b) for b in METHODS[:-1]]:
                diff=results[candidate]-results[base]
                rng=np.random.default_rng(9127)
                samples=rng.choice(diff,(3000,len(diff))).mean(1)
                low,high=np.quantile(samples,[.025,.975])
                paired.append(dict(split=split,view=view,method=candidate,baseline=base,
                                   fixed=int((diff==1).sum()),broken=int((diff==-1).sum()),
                                   delta=diff.mean(),low=low,high=high))
    write_csv(OUT/"predictions.csv",predictions)
    write_csv(OUT/"summary.csv",metrics)
    write_csv(OUT/"paired.csv",paired)
    (OUT/"nodes.json").write_text(json.dumps(cache,ensure_ascii=False),encoding="utf8")
    (OUT/"config.json").write_text(json.dumps(dict(python=sys.version.split()[0],
        platform=platform.system(),numpy=np.__version__,pillow=PIL.__version__,
        thresholds=thresholds),indent=2),encoding="utf8")
    print(len(predictions),"predictions saved")


if __name__=="__main__":
    run()

