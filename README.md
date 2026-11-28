# mouse-trackbench

[English](README.en.md)

把发表过的多动物长时跟踪方法，跑在 19 只外观相同、戴 RFID 卡的黑鼠的 4 分钟俯拍录像上，用同一个打分器对着人工确认的身份金标准打分。

- **跑了哪些**：idtracker.ai v6、TRex、SLEAP、多动物 DeepLabCut（带和不带它的 transformer 再识别）、SAM 2.1、SAM 3.1（显存不够，没跑起来）；TRex 和 SLEAP 的跟踪部分，以及三个通用跟踪器（ByteTrack、BoT-SORT、OC-SORT）跑在同一套检测框上；作为参照，我们的系统（检测、跟踪、RFID 身份层）带和不带 RFID 身份各一份。为什么选这些、为什么不选别的：`docs/methods-comparison.md`。
- **同一个打分器**：`eval/`（金标准轨迹上的逐帧身份正确率，三种给匿名编号起名的规则；穿过接触的连续性；覆盖率；按 10 秒分块的自助法区间）。
- **同一张表**：`results/final_table.csv` / `.md` 是所有数值的唯一来源。
- **一条命令**从两个数据包重算全部分数：`scripts/reproduce.sh`（数据包目前不公开，见下文）。

## 目录

    methods/<ID>/            每个运行一个目录：run.sh（唯一入口）、README.md（做了什么、改过的参数、环境、权重、算力、补丁、输出、出处）、
                             config.json（非默认参数）、env.txt（确切的包版本）、weights.sha256
    methods/_shared/<工具>/   同一工具几个运行共用的代码
    data/                    prepare_inputs.sh：从数据包生成各 run.sh 读的输入
    eval/                    score.py、retention.py、final_table.py、compare_rebuild.py
    scripts/                 reproduce.sh、make_data_release.py、make_results_release.py、verify_release.py、test.sh
    results/                 final_table.csv、final_table.md
    docs/                    methods-comparison.md（方法部分）、references.md/.bib（核实过的文献）、
                             third-party.md（许可证、外发网络请求）、datacards/、release-check.md
    paper/figures/           预留给论文图的脚本

## 数据和结果

公开的只有代码。下面两个包目前**不公开**，通过海报页面联系作者可以申请：https://neuroalliance26.murinova.com 。行为数据通过演示 MCP 服务开放，不用登录：https://demo-api.murinova.com/trumouse/mcp （那是另一条记录，不是本仓库打分用的 rec1 窗口）。

| 包 | 内容 | 许可证 |
|---|---|---|
| `rec1-identity-gold-4min-v1` | 4 分钟窗口：8 个原样视频分段、帧表、检测和跟踪输出、身份层、读卡（卡号 T01–T20）；304 道题和人工答案、逐帧金标准轨迹、打分工具 | CC BY 4.0 |
| `trackbench-results-v1` | 每个运行的输出 CSV、打分目录、最终总表 | CC BY 4.0 |

每个包都有 `SHA256SUMS`、`MANIFEST.sha256`、`DATACARD.md` 和只用标准库的 `verify_release.py`。打包和校验的脚本都在仓库里（`scripts/make_data_release.py`、`scripts/make_results_release.py`、`scripts/verify_release.py`），包的内容见 `docs/datacards/`。

## 复现数值

需要上面两个包（向作者申请）。拿到以后：

```bash
uv sync --frozen
scripts/reproduce.sh --data <rec1-identity-gold-4min-v1> --results <trackbench-results-v1>   # 约 2 分钟
```

它校验两个包，从保存的输出重新给 13 个运行打分，重建总表，并把每个数和结果包、`results/final_table.csv` 比对，全部相同才返回 0。

## 重跑某个方法

```bash
data/prepare_inputs.sh <解包后的数据包> <work>/data
methods/<ID>/run.sh ...        # 见 methods/<ID>/README.md：容器布局、GPU、环境安装
```

当时在 Linux、RTX 3090（24 GB）、CUDA 12.4 驱动上跑。确定性的运行（G01–G03、X03、M05，以及 X02 和 M03 的跟踪）能逐字节复现输出；idtracker.ai 不设随机种子，M01 只能复现流程，复现不了逐字节结果。每个 README 写了它是怎么核对的。

## 测试

```bash
scripts/test.sh     # 合成数据的单元测试、脚本语法、被跟踪文件的隐私检查
```

## 许可证

代码：AGPL-3.0-only（`LICENSE`）；理由和每个第三方许可证见 `docs/third-party.md`。数据和结果包：CC BY 4.0（不公开，申请后按这个许可证提供）。引用本仓库用 `CITATION.cff`，引用各方法用 `docs/references.bib`。
