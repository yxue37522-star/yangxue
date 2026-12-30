# 基于视觉场景图与空间关系约束的跨模态冲突推理方法研究

这是本次课程实验的 **AI 辅助参考实现**。算法及文稿由 OpenAI Codex 针对此题生成，已经在本地运行，未直接复制第三方算法项目源码。请遵循课程的独立编程要求，勿将本包作为个人独立完成的代码提交。论文数字只对应本包的这一版实现和配置。

当画面里有两个同色同形的物体时，怎样判断一句话里的多个条件是否指向同一个物体？本实验把图像区域表示为场景图节点，用方位约束筛选候选对象，再检验同一对节点能否同时满足全部条件。

## 数据和结果

- [合成数据集 data.zip](https://github.com/yxue37522-star/yangxue/blob/main/data.zip) 包含 1 320 个布局、3 960 张 PNG 图像、7 920 条图文记录和生成标注。数据由 [scenes.py](scenes.py) 生成，无需外部数据集。详见[字段及划分说明](DATASET.md)。
- [汇总表](summary.csv) 可直接在线查看。[原始结果](results.zip) 含逐句预测、节点、配置、开发组调参和配对统计。

| 评测条件 | 方法 | 两句均判断正确的图像数 | 成对正确率 |
|---|---|---:|---:|
| 主测试组，无遮挡 | 逐边判断 | 106 / 480 | 22.08% |
| 主测试组，无遮挡 | 双端绑定与四角判据 | 480 / 480 | 100.00% |
| 独立复核组，侧边遮挡 | 双端绑定与四角判据 | 458 / 480 | 95.42% |
| 独立复核组，侧边遮挡 | 加入中心修正 | 471 / 480 | 98.13% |

## 最快查看结果

直接打开 data/clean/test_0001.png 并对照下面的描述。对前者和后者的两条限定将目标分别确定为编号 1 和 0。

![同名对象样例](example.png)

> 存在一个黄色方块和一个绿色圆形，前者在蓝色圆形的左方，后者在红色圆形的上方，且前者在后者的上方。

该句冲突。黄色方块中心纵坐标为 31，绿色圆形为 15，纵轴向下增大。若改用下方另一个绿圆，最后一条能成立，但“后者在红色圆形的上方”就不成立。把末尾的“上方”换成“下方”，句子与图像一致。

## 在本地运行

下载并解压仓库后，在含有 run.py 的目录执行以下命令。环境为 Python 3.12，依赖 NumPy 和 Pillow，无需 GPU。

```shell
python -m pip install -r requirements.txt
python -m zipfile -e data.zip .
python -m zipfile -e results.zip .
python demo.py
python verify.py
python run.py
python verify.py
```

第一次校验检查打包结果，第二次校验检查本地重新推理的结果。根目录的 summary.csv 保留原始汇总，便于与重跑后的 results/summary.csv 对照。

run.py 从磁盘中的图像及中文描述开始推理，并覆盖 results 中的同名文件。缺少 data/pairs.csv 时自动生成数据。若需重建整个数据集，在项目副本中先运行 python scenes.py，再运行 python run.py。切勿同时读入 audit.json 生成坐标、样本编号、文件名或答案作为预测依据。

也可只查看一个样本，以下示例直接检验论文中的定位失败场景。

```powershell
python demo.py data/strip/confirm_0025.png "存在一个绿色方块和一个黄色圆形，前者在蓝色方块的右方，后者在红色圆形的上方，且前者在后者的右方。"
```

第一个方块原本在左，侧边截断后可见框中心右移。程序可能接受这句矛盾描述。该错误被保留，以便分析方法局限。

## 设计与复核

1. scenes.py 为每个布局生成两句仅有一个方位字不同的陈述。标签来自遮挡前的几何中心。生成器独立确定 120 个开发布局、480 个主测试布局、两组各 120 个控制布局与 480 个复核布局。
2. reason.py 的 components 仅处理图像像素，graph 构建有向关系，parse 解析固定中文句式，decide 返回冲突标签和参与推理的节点对。四邻域搜索、区域几何统计、约束判断由项目函数实现。NumPy 提供通用数组运算，Pillow 用于 PNG 读写。
3. run.py 从开发组确定形状阈值。主测试中发现侧边截断错误后才设计中心修正，随后新增独立复核组，避免仅在发现错误的原图上评价该修正。复核组是同一生成机制下的新布局，不能说明真实照片上的效果。
4. verify.py 另用文本分词和四元组穷举检查生成标签、核对图像文件、逐条比对清单、复核 72 行汇总，并抽取 44 条记录从像素重算预测。请勿用 Python 的 -O 模式跳过断言。
5. 由于图片按布局关联，成对检验在每一组每一种遮挡条件下按布局重采样。单句标签为 1 表示冲突，0 表示一致。共 1 320 个布局，3 960 张图像，7 920 条图文记录。扣除开发组 720 条，剩余 7 200 条分别由六种方法判断，得到 43 200 条预测。

| 方法名 | 用于检查最后一条关系的节点对 | 视觉判据 |
|---|---|---|
| edge | 全部同名候选 | 四角中位数 |
| bind_A | 只限制前者 | 四角中位数 |
| bind_B | 只限制后者 | 四角中位数 |
| joint_area | 同时限制两端 | 整体面积 |
| joint_corner | 同时限制两端 | 四角中位数 |
| corrected | 同时限制两端 | 四角中位数和尖端定位修正 |

所有方法均要求两项参照关系能单独成立。目标查询只用当前一句和当前图，既不读取另一句也不要求系统输出恰好一正一负。因而可能出现两句都错的情形。

## 对照论文复核

- results/config.json 记录解释器、依赖版本和阈值。validation.csv 记录开发组网格搜索，clean 与 corner 列为判对组数，满分各 120。
- results/nodes.json 记录检测中心 x、y 和修正中心 cx、cy。检测编号为前景扫描顺序，与 audit.json 的生成顺序不同。
- results/predictions.csv 中 U、V 为限定后前后两组节点，target 是当前配置找到的目标边。reason 为 no_A、no_B、direction 或 match，分别表示前者无候选、后者无候选、末项不满足或匹配成功。
- results/summary.csv 中 accuracy、precision、recall、f1 和 pair_accuracy 都是 0 至 1 的比例，pair_ok 是两句都判对的图像数量。表 2 对应 test/clean，表 3 对应 test/strip，表 4 对应 confirm/strip。图 2 比较 single、test、triple 的 clean 记录。
- results/paired.csv 的 fixed 和 broken 以布局为单位。复核组侧边遮挡条件下，corrected 相对 joint_corner 新增 13 个完整判对组，失去 0 组。471/480 为 98.125%，按四舍五入保留两位为 98.13%。
- 原论文图 1 对应 clean/test_0001.png。图 3 对比 strip/confirm_0011.png 与 strip/confirm_0025.png，可打开相应 clean 目录文件观察遮挡前的布局。

## 方法文献

下列链接对应相关研究及任务设定。本项目没有导入论文作者发布的代码、权重或数据。
- [场景图检索](https://openaccess.thecvf.com/content_cvpr_2015/papers/Johnson_Image_Retrieval_Using_2015_CVPR_paper.pdf)
- [合成场景自然语言推理](https://aclanthology.org/P17-2034/)
- [CLEVR](https://ieeexplore.ieee.org/document/8099698)
- [Winoground](https://arxiv.org/abs/2204.03162)
- [空间关系判断](https://aclanthology.org/2023.tacl-1.37/)
- [参考物与空间推理](https://aclanthology.org/2024.emnlp-main.947/)
- [利用合成数据研究空间推理](https://aclanthology.org/2025.acl-long.387/)
