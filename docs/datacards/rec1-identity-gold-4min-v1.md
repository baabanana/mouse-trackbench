---
license: cc-by-4.0
pretty_name: rec1 identity gold, 4 minutes (19 RFID-tagged mice)
viewer: false
---

# rec1-identity-gold-4min-v1

rec1 的前 4 分钟：19 只带 RFID 卡的黑鼠在大场地里的俯拍视频，加上人工确认的身份金标准和打分工具。mouse-trackbench 的方法对比全部在这 4 分钟上做。**不公开**：通过海报页面联系作者可以申请（https://neuroalliance26.murinova.com）。

English summary: 4 minutes (7,200 frames, 30 fps, 1024×1024 HEVC, 8 original 30-s chunks) of a top-down recording of 19
RFID-tagged black mice in a large arena (public site code siteE), with the v4 detector and tracker outputs, the RFID reads,
304 identity questions with human-confirmed answers, a per-frame gold trajectory (42,654 box-frames, 17 mice) and the scorer
used by the method comparison in mouse-trackbench. Card ids are pseudonymised (T01–T20). License CC BY 4.0. Not public;
available on request: contact the authors via the poster page, https://neuroalliance26.murinova.com.

| 项 | 内容 |
|---|---|
| 来源 | 发布者自己的录像：大场地（公开代号 siteE），名单 20 张卡（T20 登记了但没有鼠戴；窗口里读到 19 张），暗期，红外 |
| 窗口 | 记录 rec1 的 0:00–4:00，帧号 4052512–4059711，7,200 帧，30 fps；8 个 30 秒视频分段（HEVC 1024×1024，逐字节原样拷贝） |
| 表（`records/rec1/2026-11-03_21h/`） | `frames.csv` 帧表；`detections.csv` v4 检测（框 + 8 个关键点；检测器是 mouse-pose8 发布的 `pose8v4-x.pt`，sha256 `6a65a066…`，输入 1024、NMS IoU 0.6、分数下限 0.35）；`visual_tracks.csv` v4 视觉轨迹；`tracks.csv` v4 轨迹 + 身份层（`mouse_id` 是公开卡号）；`identity_events.csv` 身份层自己的事件；`rfid.csv` 读卡。都只含窗口内的行（读卡含前后各 1 秒） |
| 参考框 | `segments/tracks_window.csv`：上一版跟踪器在这 4 分钟的框。题目和逐帧金标准都建在这些框上，打分时把被测方法的框按 IoU ≥ 0.3 对应到它们 |
| 金标准（`eval_kit/`） | 304 道题；296 道人工确认，8 道人工标为错后未修正（不计分）；逐帧金标准轨迹 42,654 个框·帧、17 只鼠；每只鼠的金标准覆盖 |
| 打分工具 | `eval_kit/rekey_eval.py` + `idgold_cfe35ef_missingfix/`（见下文「打分工具的来源」） |
| 许可证 | 数据 CC BY 4.0（`LICENSE-DATA.txt`）；署名：The Trumouse authors，“rec1-identity-gold-4min-v1”，CC BY 4.0。`idgold_*/` 是 mouse-identity-gold 的代码，MIT（`idgold_*/LICENSE`） |

## 金标准是怎么做的

1. **出题**（mouse-identity-gold 的 `idgold questions`，种子 10）：
   - 上一版跟踪器在 0:00–10:00 的轨迹被切成段；鼠和鼠的框靠近（外扩 8 像素后相交）就算接触。
   - 每次接触切成 5 秒（150 帧）一段，每段一道题。开头和结尾各取 20 帧，开头的每个框是一个字母（A、B…），结尾的每个框是一个数字（1、2…）。
   - 断轨（一条轨迹消失后另一条在附近出现）单独出题。
   - 本包只含 0:00–4:00 的 304 道题：接触题 262 道（来自 155 次接触，其中 3 只以上的聚堆 40 次），断轨题 42 道。
2. **人工确认**（mouse-identity-gold 的检查页）：
   - 页面播放这一段，把模型的第一遍答案预填在上面；人判断每个字母在结尾是哪个数字，或者「不在」「看不清」。答案对就确认，不对就标错并改正。
   - 296 道题人工确认（`gold.json` 的 `source` 为 `human`）。
   - 8 道题（Q0068、Q0071、Q0125、Q0130、Q0135、Q0153、Q0189、Q0289）被标为错、没有改正（`human_marked_wrong_not_fixed`），没有可用的答案，不计分。它们的场景是 4 道在窝里、4 道在开阔区。标注者说这些是鼠钻进管子或窝里、跟不出来的情况；这个原因没有记在数据里。
   - 窗口里没有 RFID 自动答案或模型答案被当作金标准。
3. **逐帧金标准轨迹**（`gold_tracks_0000-0400.csv`）：
   - 用人工答案把参考轨迹段串成链，再用 RFID 锚点（鼠在读卡器上时读到的卡）给每条链定卡号。
   - 只保留接触以外、链上有卡号的帧：42,654 个框·帧，17 只鼠。
   - 20 张卡里 3 张没有金标准：T20 没有鼠戴；T05、T07 在系统输出里出现，但它们所在的链在可信帧上一次都没读到卡，定不了卡号。

## 处理

- 卡号换成 T01–T20（按原卡号排序，和 mouse-identity-gold 示例包同一套）；名单外读到的卡换成 U01…；读卡记录里印在卡上的长号码清空；读卡器名只留行列号。
- `record.json` 只留工具会读的字段（小鼠名单、坐标空间、时区偏移、光照时间、单位、关键点）和公开场地代号；记录 id 在所有文件里都换成 `rec1`。
- 视频逐字节原样拷贝（sha256 和原记录的清单一致），文件名去掉墙上时间，改成 `raw_<分段号>.mp4`。帧时间（Unix 秒）保留，读卡要靠它对齐。
- `tracks.csv` 的 `mouse`（别名）改成和公开卡号同号的 `M01…`；`identity_events.csv` 的 `details` 里的卡号也换成公开卡号。

## 打分工具的来源

- `rekey_eval.py` 和方法对比用的是同一个文件，只改了一行：idgold 目录名从 `idgold_21e72fc_missingfix` 改成 `idgold_cfe35ef_missingfix`。
- `idgold_cfe35ef_missingfix/` 是 mouse-identity-gold 主分支提交 `cfe35ef` 的 `idgold/` 包（MIT），加了一行修复：`metrics.py` 的 `UNKNOWN_IDS` 里加上 `"missing"`（「不在」不是卡号）。方法对比当时用的是提交 `21e72fc` 加同一行修复；用这个包从头重算全部 13 个方法，数值和对比的总表逐项相同（见 mouse-trackbench 的 `docs/release-check.md`）。
- 这里的提交号是 mouse-identity-gold 内部历史里的。公开仓库 https://github.com/baabanana/mouse-identity-gold 从主分支 `90f8520`（2026-11-27）的快照重新开始，只有一个提交，里面已经有这一行修复；复现不需要这些提交，包里带的就是打分时用的代码。

## 局限

1. 只有一段录像的 4 分钟。
2. 人确认时页面上预填了模型答案，盲答抽样还没做，金标准自身的误差还不知道。
3. 逐帧金标准的卡号来自 RFID 读数，接续关系由人确认；它检验的是两次读数之间身份能不能保住，不检验读卡器本身。题目答案完全来自人。
4. 聚堆过程中的身份没有定义：参考轨迹的行有约 48% 落在接触事件内，这些帧不在逐帧金标准里。
5. 题目出在上一版跟踪器有事件的地方；被测方法的框对不上参考框的条目一律算错，对框形状不同的方法偏严。
6. 同一段里的字母不独立，题目指标的 Clopper–Pearson 区间偏窄。

## 验证

拿到包以后：

```bash
python3 verify_release.py <包目录> --extract-to <新目录>       # 只用标准库：校验和、安全解包
scripts/reproduce.sh --data <包目录> --results <结果包目录>      # 在 mouse-trackbench 仓库里：从头重算全部分数并和总表比对
```

同样的输入生成的 tar 逐字节相同（成员排序、固定时间和属主），由 mouse-trackbench 的 `scripts/make_data_release.py` 生成。
