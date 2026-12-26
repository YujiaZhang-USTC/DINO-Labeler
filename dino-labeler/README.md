# DINO-Labeler：基于 DINOv3 / DINOv2 的单图框选全目录自动打标工具

本项目位于 `D:\dino-labeler`，是对 `D:\dino-tracker`（DINOv3 / DINOv2 密集特征追踪平台）的能力拓展：专为**给定一个图片目录、框选 1 张参考图后自动完成剩余所有图片打标**的工程场景打造，特别针对**车道线（细长、倾斜/弯曲、跨强阴影）与小型路面标识**进行了像素级边缘细化优化，并原生兼容 **ISAT 多边形+外接框标注格式**（完全匹配 `D:\front-1014-2`）。

---

## 一、实测基准精度（`D:\front-1014-2` 全量 348 张单图框选测试）

测试条件：**仅输入第 0 帧的 2 个矩形外接框**（未读取任何多边形真值、零训练微调），使用默认免配置模型 `dinov2-small-reg`（RTX 4060 Laptop GPU, FP16, `input_size=672`, `refinement=grabcut`），自动标注剩余 **347 张未见图片**并与原目录人工 ISAT 真值逐像素对比：

| 类别 | 未见图片数 | 多边形 Mask mIoU | 外接框 BBox mIoU | Precision@0.5 | Recall@0.5 | F1@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `front_line`（跨阴影车道线） | 347 | **98.76%** | **99.87%** | 100.00% | 100.00% | **100.00%** |
| `exit`（跨阴影蓝色圆标） | 347 | **93.41%** | **92.60%** | 100.00% | 100.00% | **100.00%** |
| **综合平均** | **347** | **96.09%** | **96.23%** | **100.00%** | **100.00%** | **100.00%** |

> 完整跑分结果与可视化叠加预览已保存在 `D:\dino-labeler\outputs\bench_front_1014_2\`（未修改原始 `D:\front-1014-2` 目录）。

---

## 二、核心特性

1. **双模式支持：实例分割（多边形）+ 普通目标检测拉框（纯矩形框）**
   - **🎨 实例分割模式**：适合车道线、不规则轮廓与 ISAT/YOLO-Seg 任务，输出像素级精准多边形 + 外接框；
   - **📦 目标检测拉框模式**：适合车辆、行人、交通标志、障碍物等普通拉框任务，输出干净的矩形框（支持相邻碎片框自动合并），并自动推荐 **YOLO-Det (`.txt`) + Pascal VOC (`.xml`, LabelImg)** + **LabelMe (`rectangle`)** + **COCO** 导出；
   - 只需在 **1 张图** 上点击两次（左上角 → 右下角）框选任意类别目标，即可自动标注整个目录的剩余图片，支持同图多类别、同类别多实例、缺类零误检。
   - 支持 **Active Labeling 质检与原地人工重标/补标闭环**：自动打标完成后，质检台默认按「**未校对最低置信度优先**」排序，可直接在右侧画布上进行：
     - **📦 直接拉矩形框 / 🔄 重拉选中框**（2 点新增拉框，或点 2 下直接替换当前选中目标的框，改拉框无需先删再画）
     - **✏️ 手绘多边形精准重标/补标**（逐点勾勒轮廓 → 闭合完成，ISAT 同款精度）
     - **🪄 画框自动抠图补标**（点 2 下由 DINO + 边缘细化自动抠出框内车道线/目标多边形）
     - **选中已有目标删除/改类别**、**一键清空本图全部标注重新标**、**还原自动打标初始结果**
     - **保存并即时同步写入所有导出格式**（ISAT / YOLO-Det / Pascal VOC XML / YOLO-Seg / LabelMe / COCO / 预览图），且自动锁定已人工校对图片
     - **一键将当前人工精标结果加入参考帧并重标其余未锁定图**（所有已人工确认/重标的图片都会被锁定保留，绝不覆盖）
     - 支持点击「📂 加载已有标注 (ISAT/YOLO/VOC) 进质检」随时接着上次的目录继续人工复核与补标。
2. **背景自相似校准 + DINO 密集特征 + Guided Filter + ROI-GrabCut**
   - **框内自动精准抠图**：画一个包含斜向/弯曲车道线的宽松矩形框时，基于框外背景自相似分布自动剔除框角路面背景，同时完整保留跨阴影区域的车道线，保证 DINO 前景原型纯净不污染。
   - **像素级清晰边缘**：将 ViT 粗粒度 Patch 概率图通过快速彩色 Guided Filter 与 ROI 局部 GrabCut 精确吸附到车道线像素边界，自动生成简洁的多边形顶点（ISAT 风格）。
3. **原生兼容 ISAT 及主流检测/分割格式一键导出**
   - **ISAT JSON + `isat.yaml`**（结构、字段与 `D:\front-1014-2` 100% 一致，可直接用 ISAT 打开复查/微调）
   - **YOLO-Det**（归一化检测框 `.txt` + `classes.txt`）与 **Pascal VOC XML**（`.xml`，直接兼容 LabelImg）
   - **YOLO-Seg**（归一化多边形 `.txt` + `classes.txt`）
   - **LabelMe JSON**（按分割/拉框自动输出 `polygon` 或 `rectangle`）、**COCO JSON**、**可视化叠加预览图 (`vis_preview/*.jpg`)**
4. **免重复装环境，一次绑定 DINOv3 永久直接下载 + 启动自动预加载**
   - 启动器会自动检测并优先复用本机已就绪的 `D:\dino-tracker\.venv`（零重复下载 PyTorch CUDA），若独立迁移到新机器则自动创建 `.venv` 并安装依赖。
   - **一次绑定永久生效**：在网页「🔑 DINOv3 一次性授权绑定」保存 1 次 Hugging Face Read Token，会自动同步写入 `D:\dino-labeler\.env` 与本机全局 Hugging Face 缓存（`D:\dino-labeler`、命令行与 `D:\dino-tracker` 全部自动继承）；以后选任意已同意协议的 DINOv3 模型点「⬇️ 下载并加载」即可直接下载，无需再填 Token。
   - **离线缓存秒开 & 启动自动预加载**：任意模型下载过 1 次后即直接从本地缓存离线加载；点「⭐ 设为启动默认（下次自动加载）」后，每次双击 `start_dino_labeler.bat` 启动即自动把默认模型预加载到 GPU 显存。

---

## 三、项目结构

```text
D:\dino-labeler\
├── start_dino_labeler.bat   # Windows 双击唯一启动入口（自动加载 .env 与默认模型预加载）
├── launch.ps1               # PowerShell 环境发现脚本
├── launch.py                # 零配置启动引导（复用 .venv、自动配镜像）
├── app_gradio.py            # Gradio 交互式自动打标、模型下载管理与质检补标工作台
├── run_cli.py               # 命令行批量自动打标 & ISAT GT 量化评测脚本
├── requirements.txt         # Python 依赖清单
├── .env.example             # 持久化配置模板（HF_TOKEN / DEFAULT_MODEL / AUTO_PRELOAD / HF_ENDPOINT）
└── dinolabeler\
    ├── __init__.py
    ├── hub_manager.py       # 持久化 HF 授权、.env 配置、本地缓存检测与模型下载管理
    ├── backbone.py          # DINOv3 / DINOv2 离线优先缓存加载与统一密集特征提取器
    ├── refinement.py        # 彩色 Guided Filter、ROI-GrabCut 边缘细化、多连通域轮廓多边形提取
    ├── engine.py            # DINOAutoLabeler 多类多参考帧原型库、k-NN 传播、冲突消解与批处理引擎
    ├── formats.py           # ISAT / YOLO-Seg / YOLO-Det / LabelMe / COCO 读写导出（支持中文路径）
    ├── visualizer.py        # 框选画布、半透明多边形+外接框叠加渲染、置信度/mIoU 曲线图
    └── evaluator.py         # ISAT Ground-Truth 自动评测（Mask mIoU、BBox mIoU、P/R/F1、FPS）
```

---

## 四、快速上手

### 方式 1：双击启动可视化 Web 工作台（最推荐）

直接双击 **`D:\dino-labeler\start_dino_labeler.bat`**，浏览器会自动打开 `http://127.0.0.1:7862`：

1. **输入图片目录**：填你的图片文件夹路径（首次打开已默认预填 `D:\front-1014-2` 供直接体验），点击 **「加载图片目录」**；
2. **框选 1 张参考图**：
   - 选择类别（默认自带 `side_line` / `front_line` / `stop_line` / `exit`，也可随时添加新类别）；
   - 在图片上**点击两次（左上角 → 右下角）**画框，可连续框选多个目标；
   - 可点击 **「🔍 预览框内精准抠图」** 实时查看 DINO+边缘细化提取出的车道线多边形；
   - （测试 `D:\front-1014-2` 时，也可点击 **「📥 导入当前图已有 ISAT 选框」** 一键导入第 0 帧外接框）；
3. **点击「🚀 开始全目录自动打标」**：
   - 自动标注目录内所有剩余图片，默认输出到独立目录 `<原目录>_autolabeled`（不会覆盖原目录文件；如需直接生成到原图目录给 ISAT 打开，可勾选「直接写入原图目录」）；
4. **质检抽查 & 原地人工重标 / 补标**：
   - 在右侧质检台按「**未校对难例优先**」逐张核查（也可点击「📂 加载已有 ISAT 标注进入质检」直接续标已有目录）：
   - **没标好的图直接人工补标**：保留原本标对的目标，切换为「手绘多边形」逐点勾勒并点击「✅ 闭合完成当前多边形」，或切换为「画框自动抠图补标」点 2 下由 DINO 自动扣出精准多边形；
   - **误检/错类直接删改**：在目标下拉框选择（或在「仅查看/点击选中」模式下直接点击目标），一键「🗑️ 删除选中目标」或「🔄 改为所选类别」；
   - **整张图想完全重标**：点「🧹 清空本图全部标注（人工重标）」后直接在画布重新勾勒；若画错可随时点「↩️ 还原自动打标初始结果」；
   - **保存与二次传播**：点「💾 保存并跳至下一张待查图 ⏭」会立即把当前修改同步写入硬盘上的 ISAT/YOLO/LabelMe/COCO/预览图并锁定本图；如果该难例具有代表性（如新光照/新类别），点「🧠 将当前人工标注加入参考帧，并重标其余未锁定图片」，系统会用你手标的高精度掩码强化 DINO 特征库，仅重跑尚未人工确认的图，已人工修正/锁定的图全部安全保留。

### 方式 2：命令行批量自动打标 (`run_cli.py`)

```powershell
# 1) 在 D:\front-1014-2 上仅用第 0 帧外接框跑全目录 1-shot 自动打标 + GT 评测 + 全格式导出
D:\dino-tracker\.venv\Scripts\python.exe D:\dino-labeler\run_cli.py `
  --image-dir D:\front-1014-2 `
  --out-dir D:\dino-labeler\outputs\bench_front_1014_2 `
  --ref-from-isat `
  --formats isat yolo_seg yolo_det labelme coco vis `
  --eval-gt

# 2) 对任意新图片目录，通过参数指定第 0 张图的参考框（category:x1,y1,x2,y2）
D:\dino-tracker\.venv\Scripts\python.exe D:\dino-labeler\run_cli.py `
  --image-dir D:\my_new_lane_folder `
  --box front_line:144,0,162,233 `
  --box exit:74,66,97,98 `
  --formats isat vis

# 3) 对任意新图片目录，弹窗手动用鼠标框选第 0 张图后自动打标其余所有图
D:\dino-tracker\.venv\Scripts\python.exe D:\dino-labeler\run_cli.py `
  --image-dir D:\my_new_lane_folder `
  --interactive `
  --categories front_line side_line stop_line exit `
  --formats isat vis
```

---

## 五、常用调参建议（车道线与复杂场景）

- **斜向 / 弯曲车道线**：保持默认的 `refinement=grabcut` 与「参考框内自动精准抠图」开启，宽松矩形框即可自动扣出精准线形。
- **同外观但位置不同的两类车道线**（例如 `front_line` 与 `side_line` 都是白色实线）：
  - 在参考图上把两类都框出来（多类联合 Softmax 会自动利用 DINO 方向与上下文特征区分）；
  - 若相机机位固定且两类区域相对稳定，可在高级选项中把「固定机位空间位置先验 (`spatial_prior_weight`)」调到 `0.15 ~ 0.30`。
- **连续行驶视频抽帧且光照/地面缓慢变化**：可勾选「启用连续帧自适应记忆库 (`sequential_memory`)」。
- **超大批量高分辨率图片提速**：将细化模式切换为 `guided`（DINO + Guided Filter）或将 `input_size` 调至 `518`。
