# 变长模型的可重放随机掩码与消耗归属

frames 的列为话段、视图、首帧逻辑号、有效帧数、填充到的帧数、随机分组。相同组的共享帧基于话段与全局帧号，channels 为同一个逻辑张量的通道序号。drop probability p 下结果为保留时 x/(1-p)，p=1 时有效值为零，p=0 时保留，填充不消耗随机身份。协议要求同一给定 64 位整数种子和逻辑身份重演可复现，具体位流方式由实现约定且需要自行记录版本。策略分组轴分别支持 frame 与 frame_channel。  组专属视图概率用于检查顶层分组存在冲突。训练步身份与作业尝试序号分别标识，复放同训练步骤和同概率版本时即使物理分片变更也保持统计位流。  slots_plans 的数字是组内保留帧数，可为零。超过有效帧并集时返回请求冲突。回填有效项按逻辑帧和通道，未选中的结果为零；仅共享掩码而值不同的两个视图各自保留张量贡献。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
