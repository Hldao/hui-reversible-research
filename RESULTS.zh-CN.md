# 洄（Hui）可逆 Transformer GPU 实验结果

洄是 WKK Lab 的可逆训练研究实现，提供普通反向、完整激活检查点和 INT8 逆残差校正。这里汇总两组常见问题的 GPU 证据。 [English results](RESULTS.md)

## 可逆训练路径能在多张 GPU 上复现吗？

历史 124M Phase 1 在四张独立的 NVIDIA RTX 5090 上各执行四条训练路径，16 次全部完成。每次运行 8,192 个训练 token，序列长度 512，batch size 2，运行 8 步，使用同一冻结提交 `b68f29e06f7d9807d4ababec32a6f16d423c8d00` 和 seed 7。同一路径的最终验证 NLL 在四张卡上的记录一致。

| 路径 | 含义 | 最终验证 NLL |
| --- | --- | ---: |
| B | 标准 Transformer，激活检查点 | 10.641054 |
| C | Hybrid75，普通反向 | 10.549279 |
| D | Hybrid75，可逆层重建，标准层用检查点 | 10.549239 |
| H | Hybrid75，FP32 逆运算重建 | 10.549239 |

[逐次复现矩阵](paper/data/rtx5090-phase1-reproduction.csv)保留配置、最终验证 NLL 和原始指标文件的 SHA-256，设备使用匿名编号。发布前重算了 16 份归档指标文件的 SHA-256，全部与原运行清单一致。这个结果说明四条路径可以在同型号的不同设备上完成短程训练并复算。长期收敛与 N2 的 50M token 试验使用各自的协议。

## N2 比完整激活检查点更快或更省显存吗？

在匹配条件的 A800、序列长度 4,096 的短探针里，完整激活检查点达到 12,102.8 token/s，N2 为 8,672.1 token/s。N2 的吞吐约为基线的 71.7%，峰值已分配显存约为基线的 100.3%。历史 43.2% 显存降低来自与保留激活的普通精确反向比较。 [A800 结果数据](paper/data/a800-results.json)

## N2 校正改善了什么？

在历史数值筛选中，N2 通过了 36/36 个检查点的直接保真门槛，未校正的逆运算通过了 24/36。四组配对的约 50M token 运行通过了内部工程容差，其结果还不足以在 +0.005 的界值下建立统计非劣性。 [审计数据](paper/data/audited-results.json) · [完整中文报告](paper/中文完整译稿.md)

[安装并运行 CPU 示例](README.zh-CN.md#安装与体验) · [版本和下载](https://github.com/Hldao/hui-reversible-research/releases/tag/v0.1.0-rc2)
