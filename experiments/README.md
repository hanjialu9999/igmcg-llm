# experiments/

实验 / 诊断 / 一次性脚本与产物目录。

## 当前目录

| 路径 | 说明 |
|------|------|
| `batch9_20261004/` | 第九批审改：三口径评估表（`report_full.md` / `e8a.md` / `e8b.md` / `v3_report.md`）、`eval_dw.py` / `eval_singlesig.py` / `build_batch9_files.py`，以及 r42 训练剖析 JSON / loss CSV。 |
| `claude_review_20261003/` | GDN 专项审查：`gdn_orientation_check.py`（delta rule 取向核对）、`gdn_chunk_proto.py`（分块并行原型）、`gdn_loop_v3.patch` + `gdn_loop_v3_check.py`（循环外提补丁与逐位对拍）。 |
| `prof_20261020/` | r57 / r58 训练步剖析：`prof_step.py` 与 `r57*.json/out`、`r58*.json/out`（默认 / pad / scan 三种口径）、`selftest_cpu.json`。 |

> 这些不是项目主流程的一部分，仅用于探索与验证；产物通常写到 `logs/` 或本目录。

### 现存子目录（历史报告 / 数据，按时间归档，保持原样不改写）

| 目录 | 说明 |
|------|------|
| `batch9_20261004/` | 2026-10-04 第九批实验报告（`report_full.md` / `e8a.md` / `e8b.md` / `v3_report.md`）。 |
| `claude_review_20261003/README.md` | 2026-10-03 审查记录。 |
| `gate_when_20261020/`、`longrange_20261020/`、`prof_20261020/` | 2026-10-20 控制器门择时、长程与剖析实验产物。 |

## 历史脚本（已删除，可从 git 历史恢复）

| 文件 | 说明 |
|------|------|
| `_show.py` | 展示 IGMCG 联合解码的生成效果（输出到 `logs/show.txt`）。 |
| `_diag_igmcg.py` | IGMCG 碎片化诊断：对比修改前后的连贯度指标。 |
| `_compare_stab.py` · `_compare_decode.py` | 对比不同模型 / 不同解码策略的生成质量与速度。 |
| `_ngram_test.py` | n-gram 先验（uni/bi/tri 插值）验证。 |
| `_detect_vocab.py` | 词表检测与匹配（定位正确的 `vocab.json`）。 |
| `_inspect_archives.py` · `_test_archives.py` | 检查 `archive_unused/` 中各类归档检查点是否可加载。 |
| `_combined_full.py` · `_combined_demo.py` | n-gram + IGMCG 联合解码完整 / 演示流程。 |
| `_dml_repro.py` · `_dml_ssm_diag.py` · `_dml_hybrid_diag.py` · `_dml_hybrid_small.py` | DML / SSM / hybrid 训练复现与失败诊断。 |
| `_hybrid_smoke.py` · `_hybrid_train_smoke.py` | hybrid 架构冒烟测试。 |
| `_run_train.py` · `_run_train_cpu.py` | 便捷启动训练的封装。 |
| `_gen_opt_test.py` | 推理优化点验证（KV-cache 一致性、速度对比、实际生成）。 |
| `_bench_enh.py` · `_bench_speed.py` | 增强 / 速度基准微基准。 |
| `_cmp_sel_full.py` | SEL 全量受控对比复现脚本（产物 `cmp_sel_full.txt`）。 |
| `_dl_c4.py` | C4 语料下载相关。 |

> 如需复用，可从对应 commit 的 git 历史中恢复。
