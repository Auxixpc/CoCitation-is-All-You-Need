# 准备数据

从[课程指定数据源](https://huggingface.co/datasets/hyworrywart/GML_Homework_Datasets_25-26/tree/main)下载需要的数据集。解压后保留文件名、原始行序与划分。只运行一个数据集时，无需下载其他七组。

```text
data/tgb-seq_processed/
├── YouTube/
│   ├── YouTube.csv
│   └── test_ns.npy
└── Taobao/
    ├── Taobao.csv
    └── test_ns.npy
```

课程数据也可以保存在仓库外。把 `GRAPH_DATA` 设为包含各数据集子目录的父目录。按系统选择一种写法，并将路径改为本地实际路径。

**PowerShell**

```powershell
$env:GRAPH_DATA = "D:\datasets\tgb-seq_processed"
python verify.py --data YouTube
```

**Linux**

```bash
export GRAPH_DATA=/path/to/tgb-seq_processed
python verify.py --data YouTube
```

| 子目录 | 图类型 | 测试查询数 | 历史长度 |
|---|---|---:|---:|
| Taobao | 二部图 | 2,406,071 | 60 |
| Yelp | 二部图 | 1,032,354 | 60 |
| GoogleLocal | 二部图 | 43,546 | 60 |
| ML-20M | 二部图 | 129,291 | 60 |
| YouTube | 非二部图 | 232,865 | 90 |
| Patent | 非二部图 | 683,323 | 60 |
| Flickr | 非二部图 | 609,679 | 90 |
| WikiLink | 非二部图 | 3,073,045 | 60 |

CSV 包含 `src`、`dst`、`time`、`split`。第 $i$ 条 `split=2` 查询对应 `test_ns.npy` 的第 $i$ 行，每行提供 100 个测试负例。评分仅使用时间戳严格早于查询的事件。EdgeBank 保存全部历史有向边。

从仓库根目录运行 `python verify.py --data` 校验全部八组文件。四个主数据集核对 CSV、事件、测试行号和候选文件的 SHA-256，另外四个数据集核对文件长度和 CRC32。原始清单见 [configs/data.json](../configs/data.json)。若校验失败，先检查下载版本与行序，避免用电子表格重新保存 CSV。
