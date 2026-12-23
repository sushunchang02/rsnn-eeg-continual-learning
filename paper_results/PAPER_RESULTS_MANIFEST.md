# 论文结果溯源清单（PAPER RESULTS MANIFEST）

> 2026-11-02 注：论文已改为单协议版本（stage3/stage4 严格层整套退出，详见
> paper_cn/iteration_log/single_protocol_journal.md）。下列 stage2/stage4 条目
> 所引内容不再出现在正文/附录中，记录保留备查；正文现行数据的权威源为
> stage1 及之前的条目。

生成：2026-10-30 整改完成后。规则：论文中每个数字/图表的唯一权威来源以本清单为准；
清单外文件一律不是论文证据。旧稿毒数字（z=15.63、finetune=0.026/0.105 单次数、
事件级 17/0.32 等）的来源（paper_daemon.py 硬编码表、被污染评估）已随整改删除或取代。

## 一、整改后实验（outputs/remediation_v2/，权威源）
| 论文位置 | 内容 | 源文件 |
|---|---|---|
| 5.3 + 表 tab:alpha | α 扫描 z 曲线、谱肘部 | alpha_sweep.json |
| 5.1 事件级 | 50 事件/灵敏度 0.78/延迟 16.4s/误报 86.1（thr 0.93） | event_level.json |
| 5.5 + 图 fig:baselines | 无锚定 12 格、微调 3 种子 0.030±0.017、er_true | noanchor.json、rerun.json |
| 5.5 + 图 fig:ablation | 置换对照（shuffled-I 0.009 / mask 0.012） | ablation_shuffled.json |
| 5.4 跨域 | γ=2 逐组遗忘（SEED/Sleep） | crossdomain_gamma2.json |
| 5.3 表 tab:iden SEED 行 | 占比 25.0%（连续综合分，4 次独立） | fraction_continuous.json |
| 逐格 loss 轨迹 | 全部训练格健康证据 | cells/（23 个单元 json） |
| 总览 | 旧数→新数对照 | SUMMARY.md |

## 二、整改前原始实验（outputs/，仍被论文引用，保留）
| 论文位置 | 源 |
|---|---|
| 5.1 检测 AUC 0.854±0.090、图 fig:kfold | q1/e0_kfold.json、e0_ensemble.json |
| 5.2 功能分化 z=16.2、探针、Jaccard | state_rc1/、state_rc1_validation/real_null_dist.npz、q1_f*/ |
| 5.5 基线 EWC/SI λ 扫描、OWM/LwF/固定 | q2/t4b_*.json、q2/t4_*.json |
| 5.4 β 扫描、γ 扫描（t6）、机制种子 | q1/e2_*.json、q2/t6_*.json、q2/t2_*/t5_*、cl_rc2/metrics.json |
| 5.5 地貌图、消融（total/noA） | q1/e3_*.json（fig:landscape）、q2/t3_*.json |
| 5.4 回归 | cl_rc3_scan/archive_v4_trainer/rc3_summary.json |

## 二·补、q1_package 补全实验包（outputs/remediation_v2/q1_package/，2026-10-31 入文）| 论文位置 | 内容 | 源文件 |
|---|---|---|
| 表 tab:base（5 种子版，替换旧单次数矩阵） | 7 方法 F 均值±std（EWC 0.0027±0.0013 最优；sf/er Welch p=0.292） | baseline_multiseed.json、powered_comparison.json、rerun.json |
| 表 tab:seq（5.4 末，新建） | T1→T2→T3 三任务序列逐种子 F | seq_t123.json |
| 表 tab:eff（4.3 实现节，新建） | RSNN 78,338p/33.6±3.1ms/0MAC/≈1.0×10⁷AC vs LSTM 221,442p/0.71ms/39.5M MAC | efficiency.json、ann_base.json |
| 表 tab:siena（5.3 跨域节，新建） | SIENA 跨库 4 条件逐组 F 与新任务 AUC（G2 零阳性跳过） | siena_cl.json、extra_seeds.json（seed1 复跑） |
| 5.1 ANN 对照句 | LSTM 基线 AUC 0.8864；CL 微调 −0.009±0.0102 / EWC −0.0106±0.0067（n=3） | ann_control.json |
| 5.1 事件级集成口径 | 集成 AUC-ROC 0.910、FP≤0.5/h 灵敏度 0.48 | event_ensemble.json |
| 5.5 基线段重写 | EWC 锚定格最优如实承认；置换对照 2 种子均值 0.0088/0.0117 | baseline_multiseed.json、ablation_shuffled.json |
| SEED 阶梯 / 补种子（正文列举与附录） | 12 格阶梯 + seed1 复跑排序一致 | crossdomain_ladder.json、extra_seeds.json |
| 稀疏基线（附录） | top-k=25% 掩码毁冠军 0.6205/0.1435；CL F 0.1347±0.0188 | sparse_act.json |
| 全部 18 矩阵汇编 | ALL_RESULTS_MATRIX.md（q1_package 与 remediation_v2 全源对照） | outputs/ALL_RESULTS_MATRIX.md |

## 二·补2、stage1 四实验（outputs/remediation_v2/decisive/stage1/，2026-11-01 入文）
| 论文位置 | 内容 | 源文件 |
|---|---|---|
| 5.4 失败解释的系统性排除段 + 表 tab:stage1（补充材料） | D1 路径对齐（69/0 有害计数，C 0.096 vs C′ 0.168）、D2 方向性（s_dir 0.995）、D3 条件矩阵（r=0/0.3/0.66 有害 40%/38%/38%，AUC 0.98/0.98/0.97）、D4a 转化检验（s_dir 臂 p=0.68 无增益） | STAGE1_VERDICT.md、path_alignment.json、d1_rows.json、directional.json、harmful_conditions.json、d3_rows.json、d4a_closedloop.json、gate.json |
| 讨论命题第三断裂 + 枢纽段定位句 + 结论收束 + 局限 s_dir 信息成本 | “逐步风险信息→乘法门控”转化环节定位 | 同上（directional.json info_cost_note） |

## 二·补3、stage2 两实验（outputs/remediation_v2/decisive/stage2/，2026-11-01 入文）
| 论文位置 | 内容 | 源文件 |
|---|---|---|
| 5.4 闭环转化段 + 表 tab:gate（D5/D6 行） | D5 对齐（门控激活率 0/20、λ≡0、方向余弦 0.775/0.785/0.773、λ 统计 mean 0.0/0.495）与 D6 操作点（75% 反馈窗 λ>0、2.4% 覆盖、配对差 +0.002、p=0.724） | d5_aligned.json、d6_operating_point.json、data_usage.json、direction_model3.json、model3_rows.json、recab_distribution.json |

## 二·补4、stage4 三实验（outputs/remediation_v2/stage4/，2026-11-02 入文）
| 论文位置 | 内容 | 源文件 |
|---|---|---|
| 5.1 末尾新增段 + 表 tab:recab_strict（新建，表 4） | E-F 严格协议递归组消融：sA/sB/sC 评价基线 0.8289/0.8340/0.8106，Sr 损伤 0.0955/0.4967/0.1866（尾部 p 0.525/0.125/0.250），Sn 损伤 0.0528/0.0233/0.0069（p 0.750/0.950/0.700），随机 40 组 0.171±0.165/0.297±0.166/0.130±0.200 | recab_strict.json |
| 5.1 末尾新增段 + 表 tab:rules（补充材料新建，表 17） | E-H 选组规则交叉比较：A 纯读出分/B 单节点递归分/C 双证据融合分 × 读出屏蔽/递归组消融，读出损伤 ≈0（−0.018–+0.019），递归损伤 0.08–0.49 高方差 | selection_rules.json |
| 3.2 优化器段（E-G 句）+ 5.4 闭环转化段（对齐臂句）+ 表 tab:gate 新增对齐臂行 + 讨论已验证机制段 + 结论未来工作 | E-G 严格协议对齐臂：n=9 细胞、配对差 −0.034（p=0.237）、遗忘 0.03–0.34；门控后位移日志首步块比 1.0000（完全抵消）、第 20 步均值 0.67（0.48–0.91，部分恢复）；AdamW 一阶近似抵消式 P·g/√(P²g²)≈sign(g) | aligned_strict.json |

## 三、已知注意事项
- seed_main_rep4 与 seed_main/rc1.json 逐元素相同（复制产物）→ SEED 独立运行 = 主文件 + rep1/2/3 共 4 次，论文按 4 次表述。
- crossdomain_reps 旧任务已结束；sleep_main_rep2–4 缺失（任务后期中断），Sleep 多种子维持单种子表述。
- 图生成脚本：scripts/make_fig_baselines.py、make_fig_baselines_v2.py、make_fig_ablation_v3.py、fig_fraction 内联脚本（见 wire 记录）；样式规范在脚本头部。
