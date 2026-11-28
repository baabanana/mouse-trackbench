# 0002 多动物长时身份跟踪：候选方法调研

> **Later corrections (2026-11-27, paper-prep).** This survey is kept as written on the day of the selection. Where it
> differs from `docs/references.md` (citations checked against the publishers) or from a run's `methods/<ID>/README.md`
> (checked against the logs), those files are correct. Known differences: the sam2 repository's `main` was still at
> 2024-12-16 (commit 2b90b9f), not "最近提交 2026-05-30"; idtracker.ai v6 is eLife vol. 14, RP107602; ADPT is eLife vol. 13;
> BoT-SORT and SAMURAI are preprints only; sleap-nn ships a GPL-3.0 LICENSE file (its package metadata says BSD-3-Clause).

调研日期：2026-11-27。只读公开页面（论文、文档、GitHub/GitLab/PyPI 元数据），没有安装或运行任何代码。
仓库的“最近提交 / 最近发布”取自 GitHub API、GitLab API、PyPI JSON，时间都是 2026-11-27 当天查的。
没能核实的内容写“未核实”。

## 场景回顾（判断依据）

- 俯拍单相机，约 1000×1000，30 fps，夜间可能是红外灰度。
- 约 19 只外观几乎相同的黑色小鼠；场地有迷宫墙、吃饭区、窝（可能有顶盖）、管子；经常叠在一起、短时消失。
- 评估片段 4 分钟（7200 帧），看穿过接触 / 重叠后编号是否还对。
- 已有自己的检测器（YOLO-pose 风格，框 + 8 个关键点）。
- 2×RTX 3090，驱动 550（CUDA ≤ 12.4），Ubuntu 22.04 容器，非 root、无 apt，可 pip/uv/conda(micromamba)；GitHub、PyPI 镜像、hf-mirror.com 可用，huggingface.co 直连不通；完全离线推理，无 GUI。
- 每个方法安装 + 跑通预算约 3 小时。

## 一、总表

说明：“外部输入”一列指能否直接吃我们的检测框 / 掩码 / 姿态点。

| 方法 | 发表 | 身份保持的原文声明 | 代码 / 最近发布 / 许可证 | 权重 / 预训练 | 安装与版本 | headless 批处理 | 外部输入 | 需要训练数据吗 | 对我们场景的主要风险 | 建议 |
|---|---|---|---|---|---|---|---|---|---|---|
| idtracker.ai 新版（v6，对比学习） | eLife 2026（VOR 2026-04-15），doi:10.7554/eLife.107602；旧版 Nature Methods 2019，doi:10.1038/s41592-018-0295-5 | 不再需要“所有动物同时可见”的片段，更准，最快 700 倍；33 段 10 分钟视频（斑马鱼、果蝇、小鼠，2–100 只），平均 IDF1 99.63%（不含交叉）/ 99.49%（含交叉），中位 99.92%；同基准 TRex 98.14% / 97.89%；旧版 v4 在一段 4 只鼠视频（m_4_2）上 93.77% | gitlab.com/polavieja_lab/idtrackerai，GPL-3.0；PyPI 最新正式版 6.0.14（2026-04-07），另有 6.0.15a0（2026-04-30）；GitLab 最近活动 2026-11-25 | 无预训练，每段视频自训练（自监督） | pip install idtrackerai；Python ≥ 3.10；torch/torchvision 需自己先装 | 能：idtrackerai --load x.toml --track | 不能（只用自己的强度阈值 / 背景减除分割） | 不需要标注；必须给 number_of_animals | 黑鼠能否靠阈值分出来取决于地面颜色和红外；墙、食盒、阴影会被当成目标，要靠 ROI 和面积阈值排除；背景减除会把长时间不动的鼠吃进背景；19 只、交叉多于基准（基准里鼠视频交叉 blob 占 9.4%）；没有 GUI 时调阈值不方便；只输出质心，不输出框 | 选 |
| TRex 2.x | eLife 2021，doi:10.7554/eLife.64000；2.x 无新论文（README 只引 2021 论文） | 背景减除下实时跟踪约 256 只；视觉身份识别约 100 只无标记个体；附录里 2 段 4 只鼠视频（含 C57BL/6），与人工核对一致率 ≥ 99.6% | github.com/mooch443/trex；最新 v2.0.1（2026-05-29），最近提交 2026-11-24；README 写 AGPL-3.0-or-later，公司使用需商业许可 | 视觉身份网络每段视频自训练；2.x 可直接加载 ultralytics YOLO .pt（框 / 旋转框 / 关键点 / 分割） | conda create -n track -c trexing trex（官方要求 Miniforge，不用 Anaconda 默认源）；Python、CUDA、PyTorch 版本未写明（未核实） | 能：-nowindow -auto_quit | 能：detect_type precomputed + detect_precomputed_file（CSV 含 frame,x,y[,w,h]）；或 -detect_type yolo 直接用我们的 YOLO 模型 | 不需要标注；track_max_individuals 应设 19 | 用阈值模式时同 idtracker.ai 的分割风险；conda 包在我们容器里能否直接跑（GLIBCXX 等）未核实；precomputed 的坐标是框左上角还是中心未核实；输出主要是质心和姿态 | 选（另做“TRex 跟踪器 + 我们的检测框”对照） |
| SLEAP（新后端 sleap-nn，PyTorch） | Nature Methods 2022，doi:10.1038/s41592-022-01426-1；新后端无新论文（未查到） | flow-shift 跟踪的 ID 切换率：果蝇 0.91 次 / 10 万帧，小鼠 22.7 次 / 10 万帧；外观 ID 模型在果蝇上 99.7%（bottom-up）/ 100%（top-down），但需要可区分个体的身份标注 | github.com/talmolab/sleap（BSD-3-Clause-Clear，v1.6.6，2026-10-20）；github.com/talmolab/sleap-nn（v0.3.5，2026-10-23；GitHub 标 GPL-3.0，PyPI 标 BSD-3-Clause，不一致） | 无小鼠俯拍通用预训练（未查到）；需用我们的数据训练 | pip/uv 安装 sleap-nn；Python 3.11–3.13；官方给 cu130 / cu128 / cu118 / cpu 的 torch 源 | 能：sleap-nn predict / train 都是命令行 | 能（姿态）：track-only 模式对已有 .slp 预测只做跟踪；sleap-io 能读 Ultralytics YOLO 姿态格式；不直接吃外部框做 top-down 第一阶段（文档未提） | 需要姿态标注（我们的 8 点数据可直接转换）；--max_tracks 19 | 纯运动跟踪在 19 只密集交叉下会累积换号；外观 ID 模型需要“每只鼠的身份标签”，我们没有；驱动 550 要选 cu118 等旧 CUDA 版本的 torch | 选（另做“SLEAP 跟踪器 + 我们的姿态点”对照） |
| DeepLabCut 3.x 多动物（maDLC）+ SuperAnimal-TopViewMouse | maDLC：Nature Methods 2022，doi:10.1038/s41592-022-01443-0；SuperAnimal：Nature Communications 2024，doi:10.1038/s41467-024-48792-2 | maDLC 在 3 只鼠旷场、亲代育幼鼠、成对狨猴、14 条鱼上验证；提供 tracklet 拼接（n_tracks）和无监督 transformer reID，原文说加入外观可进一步减少换号（具体数字未摘录）；SuperAnimal 覆盖 45+ 物种，零样本姿态，不是身份跟踪 | github.com/DeepLabCut/DeepLabCut，LGPL-3.0；v3.0.2（2026-09-23），最近提交 2026-11-26 | SuperAnimal-TopViewMouse（27 个关键点；PyTorch 版 hrnet_w32 + Faster R-CNN 检测器），经 huggingface_hub 下载 | pip install deeplabcut==3.0.2；Python ≥ 3.10，torch ≥ 2 | 能（Python API）；GUI 依赖是否可完全不装未核实 | SuperAnimal 视频推理不做跨帧身份（源码里没有跟踪）；不能直接吃我们的 YOLO 框（未查到接口） | 多动物跟踪需要建项目、标注、训练（我们的 8 点可经 sleap-io 转 DLC 格式）；n_tracks=19 | 3 小时内要完成格式转换 + 训练 + 分析，偏紧；transformer reID 在 DLC 3 PyTorch 引擎下是否完整可用未核实；黑鼠外观几乎一样，reID 可能帮不上 | 选（第二梯队） |
| SAM 2 / 2.1（视频分割，框提示） | ICLR 2025（口头报告），arXiv 2408.00714 | 通用可提示视频分割；没有针对外观相同动物的身份数字 | github.com/facebookresearch/sam2，Apache-2.0；PyPI sam2 1.1.0（2024-12-21），仓库最近提交 2026-05-30 | sam2.1_hiera_* 权重直接从 dl.fbaipublicfiles.com 下载（不经 HF） | pip install -e .；Python ≥ 3.10，torch ≥ 2.5.1；可 SAM2_BUILD_CUDA=0 跳过 CUDA 扩展编译 | 能（Python API） | 能：每只鼠用我们的框作提示 | 不需要 | 不会自动重新检测：鼠钻窝 / 进管子后再出来，可能丢失或跟到别的鼠身上；视频帧以 float32 1024² 全部读入，7200 帧约 90 GB 内存，必须分段；19 个目标逐个计算，速度未核实 | 选 |
| SAM 3 / 3.1（概念提示分割 + 跟踪） | ICLR 2026，arXiv 2511.16719 | 文本 / 示例提示，返回所有匹配实例的掩码和唯一身份；概念分割精度约为已有系统的 2 倍；SAM 3.1（2026-03-27）加入多目标共享记忆，更快 | github.com/facebookresearch/sam3，自有 “SAM License”；PyPI sam3 0.1.4（2026-05-26），最近提交 2026-11-17 | HF 上 facebook/sam3、facebook/sam3.1 是 gated，需要申请；ModelScope 上有 facebook/sam3（是否免审批未实测） | 要求 Python ≥ 3.12、PyTorch ≥ 2.7、CUDA ≥ 12.6 | 能（Python API） | 视频里的框提示 README 没写（未核实），文本提示 “mouse” 即可 | 不需要 | 驱动 550 只到 CUDA 12.4，要靠 CUDA 小版本兼容或 cu118 版 torch，未实测；权重下载要走 token；长视频显存 / 内存未核实；外观相同鼠群里的身份保持没有证据 | 备选 |
| ByteTrack | ECCV 2022 | MOT17 测试集 80.3 MOTA、77.3 IDF1、63.1 HOTA；对 9 个跟踪器 IDF1 提升 1–10 点 | 原仓库 github.com/ifzhang/ByteTrack（现指向 FoundationVision/ByteTrack），MIT，最近提交 2024-06；推荐用 boxmot 实现 | 不需要 | boxmot：pip install boxmot（v26.0.0，2026-10-27，AGPL-3.0，Python 3.10–3.13） | 能 | 能（天然就是吃外部框） | 不需要；不需要知道数量 | 纯运动 + IoU，长时间遮挡后必然换号或新开编号；这正是基线的意义 | 选（通用 MOT 基线） |
| OC-SORT | CVPR 2023 | MOT17、MOT20、KITTI、DanceTrack 等 SOTA，非线性运动强；给定检测时 CPU 700+ FPS | github.com/noahcao/OC_SORT，MIT，最近提交 2026-04-21；boxmot 里有 OcSort | 不需要 | 同 boxmot | 能 | 能 | 不需要 | 同 ByteTrack | 可作为基线的第二个对照（同一库，零额外成本） |
| BoT-SORT | 只查到 arXiv 2206.14651，正式发表未核实 | MOT17/MOT20 排名靠前（未摘录数字） | github.com/NirAharon/BoT-SORT，MIT，最近提交 2024-08；boxmot 里有 BotSort | ReID 权重可选 | 同 boxmot | 能 | 能 | 不需要 | 外观 ReID 对外观相同的黑鼠帮助有限，还要额外下载 ReID 权重 | 不选作主基线 |
| Live Mouse Tracker | Nature Biomedical Engineering 2019，doi:10.1038/s41551-019-0396-1 | 最多 4 只鼠，连续数天，深度红外相机 + RFID 保证身份 | github.com/fdechaumont/lmt-analysis（分析脚本），GPL-3.0，v1.0.7（2025-03-27） | — | — | — | 不能 | 需要硬件 | 依赖深度相机和 RFID，我们没有；只验证到 4 只 | 不选 |
| vmTracking | PLOS Biology 2025，doi:10.1371/journal.pbio.3003002 | 用 maDLC/SLEAP 结果画“虚拟标记”再用单动物模型跟踪；5 只 C57BL/6J 在黑背景、3 只在白背景，拥挤遮挡下优于 maDLC | 不是新软件，是基于 DLC/SLEAP 的流程（JoVE 有操作协议） | — | 依赖 DLC/SLEAP | 取决于 DLC/SLEAP | 间接 | 需要在虚拟标记视频上重新标注、训练 | 19 只需要 19 种可区分的虚拟标记颜色；标注和修正工作量远超 3 小时 | 不选 |
| ADPT | eLife 2025，doi:10.7554/eLife.95709 | 10 只无标记鼠身份识别 93.16%；自由互动鼠 90.36%，时间校正后 99.72% | github.com/tangguoling/ADPT，无许可证声明，最近提交 2026-11-08；TensorFlow 2 | — | TF2 | 未核实 | 未核实 | 需要每只鼠单独的身份训练视频（有监督分类） | 我们没有每只鼠的身份标签；无许可证 | 不选 |
| SAMURAI | 只查到 arXiv 2411.11922，正式发表未核实 | 单目标跟踪：LaSOT_ext AUC +7.1%，GOT-10k AO +3.5% | github.com/yangchris11/samurai，Apache-2.0，最近提交 2025-03-18 | 用 SAM 2 权重 | 同 SAM 2 | 能 | 单目标框 | 不需要 | 单目标跟踪器，19 只要跑 19 遍且互不约束 | 不选 |
| DAM4SAM（SAM2.1++） | CVPR 2025 | 单目标跟踪，7 个基准中 6 个 SOTA（扩展版 13 个中 10 个） | github.com/jovanavidenovic/DAM4SAM，Apache-2.0，最近提交 2026-09-25 | 用 SAM 2.1 权重 | 同 SAM 2 | 能 | 单目标框 | 不需要 | 同 SAMURAI，单目标 | 不选（可作为 SAM 2 单目标抗干扰的后续实验） |
| SAM2MOT | AAAI 2026，doi:10.1609/aaai.v40i7.37455 | DanceTrack 上 +2.1 HOTA、+4.5 IDF1 | github.com/TripleJoy/SAM2MOT，Apache-2.0；仓库只有 README，写“代码即将发布” | — | — | — | 设计上吃检测框 | 不需要 | 代码未公开 | 不选 |
| 双向 VOS（Cutie）身份修正流程 | 只是 bioRxiv 预印本，doi:10.1101/2025.09.22.677949 | 160+ 小时田鼠双鼠视频，换号减少两个数量级，人工只看 < 0.3% 帧 | 未核实 | — | — | — | 掩码 | 需要人工复核 | 未正式发表；原文自己说多只完全遮挡时会丢身份 | 不选 |

## 二、建议“选”的方法：怎么跑

### 1. idtracker.ai v6

文档：安装 https://idtracker.ai/latest/install/installation.html ，命令行用法 https://idtracker.ai/latest/user_guide/usage.html ，输出结构 https://idtracker.ai/latest/user_guide/output_structure.html 。

安装（用户态）：
- micromamba create -n idt python=3.11，然后先装 torch/torchvision（驱动 550 用 cu121 或 cu118 的源，例如 pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121），再 pip install idtrackerai==6.0.14。PyPI 上写明 Python ≥ 3.10、需要先有 PyTorch（https://pypi.org/project/idtrackerai/ ）。
- 文档建议装完跑 idtrackerai_test 自检（来源：安装页，见上）。

运行（无 GUI）：
- idtrackerai --load settings.toml --track；命令行参数会覆盖 toml，例如 --number_of_animals 19（usage 页）。
- 关键参数（usage 页列出的名字）：video_paths、number_of_animals=19、intensity_ths（黑鼠比地面暗，用低端区间）、area_ths（按单只鼠面积设上下限）、roi_list（只保留场地内部，排除迷宫墙外、食盒等暗区）、use_bkg（是否背景减除）、background_subtraction_stat（median/mean/max/min）、number_of_frames_for_background（默认 50）、check_segmentation（若为 true，某帧 blob 多于动物数就停止；我们场景建议关掉）、tracking_intervals、device（如 "cuda:0"）、trajectories_formats。
- 输出：session 目录下 trajectories/，可选 h5 / npy / pickle / csv / csv_tidy / parquet。主字段 trajectories 形状 (N_frames, N_animals, 2)，像素坐标；丢失时为 NaN；id_probabilities 在未找到时为 0。不输出框，只有质心（output_structure 页）。评估时要用质心去匹配我们的真值框。

已知的坑 / 需要先确认的事：
- 分割参数平时靠 GUI 的分割窗口调，我们没有显示器。可以先抽几帧，用同样的阈值 + 面积规则在自己的脚本里预览，再写进 toml。
- 依赖里有 pyqt6（PyPI requires_dist），纯终端模式下是否会触发 Qt 加载、是否缺系统库，未核实；若报错可试 QT_QPA_PLATFORM=offscreen（未核实）。
- 背景减除用 50 帧统计背景，长时间不动的鼠（睡在窝里）会被当成背景；地面是浅色时，可能不开背景减除、只用强度阈值更稳。
- 红外夜间视频要单独定阈值。
- 鼠钻窝、管子时短时消失：新版不再要求所有动物同时可见（论文主结论），这是它比旧版和 TRex 更适合我们的地方。

### 2. TRex 2.x

文档：https://trex.run/docs/ ，安装 https://trex.run/docs/install.html ，参数 https://trex.run/docs/parameters_trex.html ，快速上手 https://trex.run/docs/quickstart.html 。

安装：
- conda create -n track -c trexing trex（官方写明用 Miniforge，不支持 Anaconda 默认源）。用 micromamba 是否等价未核实，建议 micromamba create -n track -c trexing -c conda-forge trex 试一次。
- FAQ 里提到 Linux 上可能出现 GLIBCXX_3.4.xx 错误，给的办法是 conda install -c conda-forge libstdcxx-ng。

三种跑法（可以都跑，作对照）：
- A. 官方传统流程（背景减除 + 阈值）：trex -i video.mp4 -task convert -detect_type background_subtraction -detect_threshold 50（quickstart 原文例子），再跟踪。
- B. 用我们的 YOLO 模型做检测：trex -i video.mp4 -task convert -detect_type yolo -m our_model.pt（quickstart 原文例子）。参数 detect_model 要求是 ultralytics 兼容的 .pt；detect_conf_threshold 默认 0.1，detect_iou_threshold 默认 0.5，detect_keypoint_names 可写关键点名。前提是我们的检测器是 ultralytics 格式，否则用 C。
- C. 直接喂我们的检测结果：detect_type precomputed，detect_precomputed_file 指向 CSV（或 npz）。源码 PrecomuptedDetection.cpp 里按列名找 frame、x、y，以及可选的 w/width、h/height；没有 w/h 或列名含 centroid 时按质心处理（https://github.com/mooch443/trex/blob/main/Application/src/tracker/python/PrecomuptedDetection.cpp ）。x/y 是框左上角还是中心，未核实，需要先用一小段确认。

跟踪关键参数：track_max_individuals=19（默认 1024，意思是同时分配的最大个体数）；auto_train=true（自动用最好的 tracklet 训练视觉身份网络并应用）；visual_identification_version（默认 v118_3，可选 v200 等）；track_max_speed、track_size_filter 按鼠的尺度设；gpu_torch_device=cuda:0；无界面运行加 -nowindow -auto_quit（auto_quit 会保存结果、导出 CSV 并退出）。

输出：output_format 可选 npz（默认）或 csv；output_fields 默认含 X、Y（质心）等；姿态、视野等只在 npz 里。是否导出框未核实。

已知的坑：AGPL-3.0，公司使用要商业许可（README）；conda 包内置的 PyTorch/CUDA 版本未写明，驱动 550 能否用未核实；文档说仍在活跃开发、频繁更新。

### 3. SLEAP（sleap-nn 0.3.x）

文档：安装 https://nn.sleap.ai/v0.3.5/installation/ ，跟踪 https://nn.sleap.ai/v0.3.5/guides/tracking/ ，框检测 top-down https://nn.sleap.ai/v0.3.5/guides/bbox-topdown/ ，格式转换 https://io.sleap.ai/latest/formats/ 。

安装：
- 只装后端，不需要 GUI：在 Python 3.11–3.13 环境里 pip install sleap-nn --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu118（官方页给了 cu118 这一档；页面也说可以换成其他 PyTorch 支持的 CUDA 版本）。驱动 550 不要用默认的 cu128 / cu130。
- 数据转换：sleap-io 能读写 Ultralytics YOLO 姿态格式和 DeepLabCut 格式（sleap-io README），所以我们的 8 点标注可以直接转成 .slp。具体函数名以 io.sleap.ai 为准（未核实）。

两种跑法：
- A. 用我们的 8 点数据训练 SLEAP 自己的模型，再跟踪：sleap-nn config labels.slp --auto --pipeline topdown_bbox_centernet -o config.yaml（bbox-topdown 页原文）或 centroid + centered_instance；训练后 sleap-nn predict -i video.mp4 -m models/... -t --candidates_method local_queues --tracking_window_size 10 --max_tracks 19（跟踪页拥挤场景例子把 10 改成 19）。可再试 --use_flow（光流 flow-shift）、--use_kalman。
- B. 只用 SLEAP 跟踪器 + 我们的姿态点：把我们逐帧的框 + 8 点预测转成 .slp，然后 sleap-nn predict -i ours.slp --tracking --max_tracks 19（不给 --model_paths 时就是 track-only，跟踪页原文）。同一入口还能切 --tracker bytetrack / ocsort / botsort，加 --link_tracklets 做闭集身份连接。

关键参数：--max_tracks（只在 local_queues 下生效，会自动切换）、--tracking_window_size（默认 5）、--features（keypoints/centroids/bboxes/masks/embeddings）、--scoring_method（oks/iou/euclidean_dist 等）、--track_matching_method（hungarian/greedy）、--post_connect_single_breaks。

输出：.slp（HDF5），实例带 track；bbox 流程里检测框存在 LabeledFrame.bboxes。可用 sleap-io 导出 CSV / analysis h5。

已知的坑：外观 ID 模型（supervised ID）要每只鼠有固定身份标签，我们没有，不要指望；embedding 跟踪需要另训外观嵌入模型，训练方式文档没写清；sleap-nn 许可证在 GitHub（GPL-3.0）和 PyPI（BSD-3-Clause）上写法不一致。

### 4. DeepLabCut 3.x 多动物（第二梯队）

文档：多动物跟踪流程 https://github.com/DeepLabCut/DeepLabCut/blob/main/docs/main-workflows/multi-animal-tracking.md ，模型库 https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html 。

安装：pip install deeplabcut==3.0.2，外加 torch（Python ≥ 3.10，torch ≥ 2，见 pyproject.toml）。SuperAnimal 权重通过 huggingface_hub 下载，理论上设 HF_ENDPOINT=https://hf-mirror.com 即可（未实测）。

流程要点：
- 建多动物项目，individuals 写 19 个，关键点用我们的 8 点；我们的标注经 sleap-io 转成 DLC 格式导入。
- 可用 SuperAnimal-TopViewMouse 做初始化（模型库页的迁移学习例子用 model_name="hrnet_w32"、detector_name="fasterrcnn_resnet50_fpn_v2"；TopViewMouse 是 27 点，和我们的 8 点要做映射，具体 API 以文档为准）。
- 训练后 deeplabcut.analyze_videos(...)：3.0 起默认 auto_track=True，一步出带身份的 .h5；也可以 auto_track=False 后手动 convert_detections2tracklets、stitch_tracklets(..., n_tracks=19)；跟踪参数在 inference_cfg.yaml（iou_threshold、max_age、min_hits 等）。
- 可选 deeplabcut.transformer_reID(config, videos, n_tracks=19) 做无监督外观 reID（文档原文）。

输出：.h5（pandas 多级列：scorer / individuals / bodyparts / x,y,likelihood）。

已知的坑：deeplabcut.video_inference_superanimal 只出逐帧姿态，不做跨帧身份（源码里没有跟踪逻辑），所以“零样本 SuperAnimal”拿不到身份，必须走项目 + 训练流程；transformer_reID 在 PyTorch 引擎下是否完整可用未核实；3 小时预算偏紧。

### 5. SAM 2.1（我们的框作提示）

来源：仓库 https://github.com/facebookresearch/sam2 ，setup.py，sam2/utils/misc.py，sam2/sam2_video_predictor.py。

安装：Python ≥ 3.10、torch ≥ 2.5.1（驱动 550 可用 torch 2.5.1 + cu121/cu124）；git clone 后 SAM2_BUILD_CUDA=0 pip install -e .（跳过可选 CUDA 扩展，setup.py 注释写明可这样关掉）。权重 sam2.1_hiera_large.pt 等从 https://dl.fbaipublicfiles.com/segment_anything_2/092824/ 直接下载（checkpoints/download_ckpts.sh），不经 HF。

跑法：
- 视频先拆成 JPEG 目录（文件名 <帧号>.jpg）；MP4 直读要 decord。
- predictor.init_state(video_path, offload_video_to_cpu=True, offload_state_to_cpu=True)；第 0 帧对 19 只鼠各调一次 add_new_points_or_box(state, frame_idx=0, obj_id=i, box=[x1,y1,x2,y2])（框来自我们的检测器）；然后 propagate_in_video。
- 分段：load_video_frames 把所有帧存成 float32 的 (N, 3, 1024, 1024)，7200 帧约 90 GB 内存，所以要按几百帧一段跑，段与段之间用上一段末帧的掩码重新提示同一个 obj_id。

输出：每帧每个 obj_id 的掩码，框和质心要自己从掩码算。

已知的坑：SAM 2 不会自己重新检测，鼠钻进窝里再出来后可能丢失或跟到相邻的鼠上；外观相同的目标容易被记忆混淆（DAM4SAM、SAMURAI 就是针对这个问题的单目标改进）；19 个目标的速度未核实。

### 6. 通用 MOT 基线：ByteTrack（boxmot 实现）

来源：https://github.com/mikel-brostrom/boxmot ，参数文件 boxmot/configs/trackers/bytetrack.yaml。

安装：pip install boxmot（v26.0.0，Python 3.10–3.13，AGPL-3.0）。ByteTrack 不需要 ReID 权重。

用法：from boxmot import ByteTrack；tracker = ByteTrack()；每帧 tracks = tracker.update(dets, frame)，dets 是 N×6 的 [x1, y1, x2, y2, conf, cls]；README 例子里 tracks[:, 4] 是编号。同库还有 OcSort、BotSort、DeepOcSort、HybridSort、BoostTrack 等，换一个类名即可。

关键参数（bytetrack.yaml 默认值）：track_thresh 0.6、match_thresh 0.9、min_conf 0.1、max_lost_frames 30（按帧计，不随 fps 缩放；鼠短时消失，可调到 90–300 看效果）。

如果 AGPL 不合适，备选是 roboflow 的 trackers 库（Apache-2.0，2.7.0，含 SORT、ByteTrack、OC-SORT；https://github.com/roboflow/trackers ）。

## 三、“不选”的原因（每个一句）

- Live Mouse Tracker：要深度红外相机加 RFID，原文只验证到 4 只，我们两样硬件都没有。
- vmTracking：不是新软件，是在 DLC/SLEAP 上加“虚拟标记视频 + 重新标注训练”的流程，19 只的标注和修正量远超 3 小时。
- ADPT：身份识别是有监督分类，要每只鼠单独的训练视频，仓库没有许可证，还是 TensorFlow。
- SAMURAI：单目标跟踪，只有 arXiv，正式发表未核实。
- DAM4SAM：CVPR 2025，但是单目标跟踪，19 只要跑 19 遍且互不约束。
- SAM2MOT：AAAI 2026，但仓库只有 README，代码未发布。
- BoT-SORT：只查到 arXiv；主要增益来自外观 ReID，对外观相同的黑鼠意义不大（boxmot 里顺手可跑，但不作主基线）。
- SAM 3 / 3.1：列为备选而不是“选”，原因是要求 CUDA ≥ 12.6 和 PyTorch ≥ 2.7（驱动 550 只到 12.4）、权重是 gated，3 小时内装不上的风险高；如果前几个都跑通了，再用 ModelScope 或带 token 的 hf-mirror 拿权重试。
- 双向 VOS（Cutie）身份修正：只是 bioRxiv 预印本，而且依赖人工复核。
- idtracker.ai 旧版（v4/v5）：被 v6 取代，新论文里 v6 精度和速度都更好，不单独跑。

## 四、最终推荐

方法（5 个 + 1 个基线）：
1. idtracker.ai v6：论文结论正好针对“很少有所有动物同时可见的片段”，自监督、不用标注；能否分割出黑鼠要先看一帧确认。
2. TRex 2.x：既能用传统阈值，也能直接用我们的 YOLO 模型或预计算检测，可以把“分割问题”和“身份问题”拆开看。
3. SLEAP（sleap-nn）：领域标准；我们的 8 点数据可直接转换训练；track-only 模式可以单独评估它的跟踪器。
4. DeepLabCut 3.x 多动物：领域标准，有 n_tracks 拼接和无监督 reID；第二梯队，时间紧时可放到最后。
5. SAM 2.1：通用视频分割基线，用我们的框作提示；权重直接下载，不受 HF 限制。
6. 基线：ByteTrack，用 boxmot 的实现跑在我们的检测框上（同库的 OcSort 顺带跑一个）。

备选：SAM 3.1（装得上再跑）。

可以另外做“它的跟踪器 + 我们的检测”对照的：
- TRex：detect_type precomputed（CSV 框）或 -detect_type yolo -m 我们的模型。
- SLEAP：track-only 模式，把我们的框 + 8 点转成 .slp，再跑 classic/flow 跟踪器（以及同入口的 bytetrack/ocsort）。
- SAM 2.1：本来就是用我们的框做提示。
- ByteTrack / OC-SORT（boxmot）：本来就是。
- 不能做的：idtracker.ai（只能用自己的分割）；DLC（没找到吃外部框的接口，未核实）；SAM 3（视频框提示文档没写，未核实）。

## 五、出处

论文
- idtracker.ai 新版，eLife 2026：https://doi.org/10.7554/eLife.107602 ；全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC13082788/
- idtracker.ai，Nature Methods 2019：https://doi.org/10.1038/s41592-018-0295-5
- TRex，eLife 2021：https://doi.org/10.7554/eLife.64000 ；全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC8096434/
- SLEAP，Nature Methods 2022：https://doi.org/10.1038/s41592-022-01426-1
- maDLC，Nature Methods 2022：https://doi.org/10.1038/s41592-022-01443-0 ；全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC9007739/
- SuperAnimal，Nature Communications 2024：https://doi.org/10.1038/s41467-024-48792-2
- Live Mouse Tracker，Nature Biomedical Engineering 2019：https://doi.org/10.1038/s41551-019-0396-1
- vmTracking，PLOS Biology 2025：https://doi.org/10.1371/journal.pbio.3003002 ；全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC11845028/
- ADPT，eLife 2025：https://doi.org/10.7554/eLife.95709 ；全文 https://pmc.ncbi.nlm.nih.gov/articles/PMC12055000/
- SAM 2，ICLR 2025：https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c1f6a8cbf2da59ebf2c802b4f742cd-Abstract-Conference.html ；口头报告页 https://iclr.cc/virtual/2025/oral/31878
- SAM 3，ICLR 2026：https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html ；https://arxiv.org/abs/2511.16719
- SAMURAI：https://arxiv.org/abs/2411.11922
- DAM4SAM，CVPR 2025：https://cvpr.thecvf.com/virtual/2025/poster/35133
- SAM2MOT，AAAI 2026：https://ojs.aaai.org/index.php/AAAI/article/view/37455
- ByteTrack，ECCV 2022：https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php
- OC-SORT，CVPR 2023：https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.pdf
- BoT-SORT：https://arxiv.org/abs/2206.14651
- 双向 VOS 预印本：https://doi.org/10.1101/2025.09.22.677949

代码与文档
- idtracker.ai：https://gitlab.com/polavieja_lab/idtrackerai ；https://pypi.org/project/idtrackerai/ ；https://idtracker.ai/latest/
- TRex：https://github.com/mooch443/trex ；https://github.com/mooch443/trex/releases ；https://trex.run/docs/
- SLEAP：https://github.com/talmolab/sleap ；https://github.com/talmolab/sleap-nn ；https://nn.sleap.ai/v0.3.5/ ；https://github.com/talmolab/sleap-io
- DeepLabCut：https://github.com/DeepLabCut/DeepLabCut ；https://github.com/DeepLabCut/DeepLabCut/blob/main/deeplabcut/modelzoo/video_inference.py ；https://github.com/DeepLabCut/DeepLabCut/blob/main/pyproject.toml
- SAM 2：https://github.com/facebookresearch/sam2 ；SAM 3：https://github.com/facebookresearch/sam3 ；ModelScope：https://modelscope.cn/models/facebook/sam3 ；hf-mirror gated 下载说明：https://hf-mirror.com/
- boxmot：https://github.com/mikel-brostrom/boxmot ；roboflow trackers：https://github.com/roboflow/trackers
- 其他：https://github.com/fdechaumont/lmt-analysis ；https://github.com/tangguoling/ADPT ；https://github.com/yangchris11/samurai ；https://github.com/jovanavidenovic/DAM4SAM ；https://github.com/TripleJoy/SAM2MOT ；https://github.com/noahcao/OC_SORT ；https://github.com/NirAharon/BoT-SORT ；https://github.com/ifzhang/ByteTrack
