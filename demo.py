"""不读取答案。可提供任意符合句型、色板及几何约定的图片和文本。"""
import sys
from PIL import Image
import numpy as np
from scenes import DATA
from reason import components,graph,decide,METHODS

def demo(image_path, sentence):
    with Image.open(image_path) as im:
        nodes=components(np.array(im.convert("RGB")))
    print(sentence)
    for n in nodes:
        print(n["id"],n["color"],(n["x"],n["y"]),"->",(n["cx"],n["cy"]))
    for mode in METHODS:
        f,tau=("area",.75) if mode=="joint_area" else ("corner",.50)
        g=graph(nodes,f,tau,mode=="corrected")
        pred,trace=decide(g,sentence,mode)
        print(mode,"冲突" if pred else "一致",trace)


if __name__=="__main__":
    if len(sys.argv)==3:
        demo(*sys.argv[1:])
    else:
        for w in "上下":
            demo(DATA/"clean/test_0001.png","存在一个黄色方块和一个绿色圆形，前者在蓝色圆形的左方，后者在红色圆形的上方，且前者在后者的"+w+"方。")

