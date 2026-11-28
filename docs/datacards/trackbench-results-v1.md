---
license: cc-by-4.0
pretty_name: trackbench results v1 (method comparison on rec1, 4 minutes)
viewer: false
---

# trackbench-results-v1

mouse-trackbench 方法对比的全部结果：每个方法在 rec1 前 4 分钟上的原始输出、统一打分的输出，以及最终总表。**不公开**：通过海报页面联系作者可以申请（https://neuroalliance26.murinova.com）。总表本身也在 mouse-trackbench 仓库的 `results/` 里。

English summary: raw outputs of 13 runs (our system B02, its tracker without RFID B03, three generic trackers on the v4
boxes G01–G03, two published trackers on the v4 boxes X02–X03, six published methods with their own detection M01–M05 and
M04b) on rec1 0:00–4:00, scored by one scorer, plus the final numbers table. M06 (SAM 3.1) was not run. License CC BY 4.0.
Not public; available on request: contact the authors via the poster page, https://neuroalliance26.murinova.com. The final table itself is also in
the mouse-trackbench repository (`results/`).

| 项 | 内容 |
|---|---|
| 结果 | `results/<ID>.csv`，统一格式 `frame_id,track_id,cx,cy,w,h[,mouse_id]`。只有 B02（我们的系统，带 RFID 身份）有 `mouse_id`，已换成公开卡号 T01–T20；其余都是方法给的匿名编号，原样拷贝 |
| 打分 | `scored/<ID>/`：mouse-trackbench 的 `eval/score.py`、`eval/retention.py`（三种对应方式），用 rec1-identity-gold-4min-v1 的打分工具在这些结果上从头跑出来的；打分器写的绝对路径改成了包内相对路径，日志文件没放进来 |
| 总表 | `final_table.csv` / `final_table.md`：对比的唯一数值来源；生成时和论文用的总表逐格比对，完全一致 |
| 方法怎么跑的 | 见 mouse-trackbench 的 `methods/<ID>/README.md`（版本、改过的参数、权重、算力、补丁） |
| 不在包里 | 我们系统的代码和规则不公开，只有它的输出（B02、B03）；上一版系统的结果不在对比里 |
| 许可证 | CC BY 4.0（`LICENSE-DATA.txt`） |

## 验证

拿到包以后：

```bash
python3 verify_release.py <包目录> --extract-to <新目录>
scripts/reproduce.sh --data <rec1-identity-gold-4min-v1 包目录> --results <本包目录>   # mouse-trackbench：重新打分，逐项和本包比对
```

同样的输入生成的 tar 逐字节相同，由 mouse-trackbench 的 `scripts/make_results_release.py` 生成。
