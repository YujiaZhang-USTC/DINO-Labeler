# DINO Labeler

基于 DINOv2 / DINOv3 语义特征的本地交互式图像标注工具集合，包含从原始版本到 1.4 的完整演进。工具在本机运行、仅供单用户使用，工作台只监听 `127.0.0.1`，不依赖云端标注服务。

## 版本一览

| 目录 | 版本 | 主要能力 |
|---|---|---|
| [`dino-labeler-v1.4`](dino-labeler-v1.4/README.md) | **1.4（最新推荐）** | 新增 **Q 点选自动抠图**（点空白新增、点已有目标替换并保留原类别、Alt+点击重叠新增）和**确认后左栏原位保留**；保留 1.3 的自动疑点筛选、只读进度与交接清单，支持按项目记住筛选/排序 |
| [`dino-labeler-v1.3`](dino-labeler-v1.3/README.md) | 1.3 | 复核队列自动疑点筛选与评分、`refine_iou` 细化分歧记录、只读进度与交接清单（`handoff_checklist_v13.md` / `progress_v13.json`） |
| [`dino-labeler-v1.2`](dino-labeler-v1.2/README.md) | 1.2 | 画布编辑、类别维护、历史版本与撤销、异常容错、模型管理与评测导出；DINOv3 默认走 ModelScope 免 Token 下载，HF Token 作为可选回退 |
| [`dino-labeler-v1.1`](dino-labeler-v1.1/README.md) | 1.1 | 独立 Web 工作台（FastAPI 本机服务 + 无构建静态前端）、人工复核与续标、ISAT/YOLO/VOC 导入导出 |
| [`dino-labeler`](dino-labeler/README.md) | 原始版（v1.0） | 单图框选全目录自动打标（Web 工作台 + `run_cli.py` 命令行），作为最初基线 |

每个版本目录彼此独立，可并存使用；工作目录也使用不同后缀（`_autolabeled_v11` 至 `_autolabeled_v14`），1.4 留空工作目录时会按已有 v14 → v13 → v12 → v11 项目自动沿用。

## 快速开始（v1.4）

推荐 Python 3.11，与本地测试环境一致。

1. 进入 `dino-labeler-v1.4` 目录，安装依赖：

   ```powershell
   pip install -r requirements.txt
   ```

2. 双击 `start_dino_labeler.bat`（或运行 `python launch.py`），等待浏览器自动打开。默认地址为 `http://127.0.0.1:7863`，端口被占用时会自动切换到相邻端口。
3. 在页面左上角选择原图目录与任务类型，按右侧说明完成参考帧设置和自动标注。新建项目默认输出到原图目录旁的 `_autolabeled_v14` 文件夹。

各版本的详细操作、快捷键与算法说明请直接查看对应目录下的 `README.md`，最新功能以 [`dino-labeler-v1.4/README.md`](dino-labeler-v1.4/README.md) 为准。

## 模型与本地配置

仓库只包含源码与文档，以下本地内容已通过 `.gitignore` 排除：

- `.env`（本地配置；可按需自行创建，字段可参考 [`dino-labeler/.env.example`](dino-labeler/.env.example)）
- `models/`（模型权重，单个 DINOv3 权重约 1.2 GB，超过 GitHub 仓库限制）
- `outputs/`、`__pycache__/`、SQLite 项目数据库及 zip 压缩包

模型可在首次运行时从 ModelScope（DINOv3 默认，免 Token）、Hugging Face 本地缓存或手工导入的本地模型目录获取，详见各版本 README 的“模型获取与模型管理”章节。

## 离线测试

在已安装依赖的环境中，进入对应版本目录执行：

```powershell
python -m unittest discover -s tests -v
```

测试仅构造临时数据与合成特征，不下载模型。建议设置 `HF_HUB_OFFLINE=1` 与 `GRADIO_ANALYTICS_ENABLED=False`。v1.4 当前包含 31 项离线测试，覆盖项目状态、导出兼容、模型绑定接口、疑点规则、细化 IoU、只读交接清单、v11–v14 目录兼容及点选接口的只读与并发保护。
