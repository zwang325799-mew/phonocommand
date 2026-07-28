# PhonoCommand 论文实验使用指南

本指南说明如何在 `/data/users/zihan/code/PhonoCommand` 中完成：

- PhonoCommand / CLAP-IPA 的 FSC 实验
- ASR + Levenshtein 模糊匹配基线
- Validation 阈值校准
- Test 集最终评估
- 结果文件检查与论文对比

---

## 1. 进入环境

```bash
conda activate phonocommand
cd /data/users/zihan/code/PhonoCommand
```

基础测试：

```bash
pytest -q
```

---

# 一、PhonoCommand / CLAP-IPA 实验

## 2. 实验流程

```text
音频
→ CLAP-IPA speech encoder
→ speech embedding
→ 与固定命令的 IPA embedding 比较
→ Top-1 / Top-2
→ score / margin
→ rejection
```

固定命令来自：

```text
outputs/fsc/commands.json
```

FSC 样本定义：

```text
transcription 属于这 8 个命令
→ known

transcription 不属于这 8 个命令
→ unknown_speech
```

## 3. Validation 打分

完整运行：

```bash
python scripts/fsc_experiment.py score-valid
```

小规模检查：

```bash
python scripts/fsc_experiment.py score-valid   --known-limit 20   --unknown-limit 100
```

通常不要使用：

```bash
--force-select-commands
```

否则会重新选择命令，导致和 ASR baseline 不可直接比较。

输出：

```text
outputs/fsc/valid_scores.csv
```

主要字段：

```text
audio_path
sample_type
expected_text
top1_text
top1_score
top2_text
top2_score
margin
top1_correct
```

## 4. Validation 阈值校准

```bash
python scripts/fsc_experiment.py calibrate
```

显式指定安全约束：

```bash
python scripts/fsc_experiment.py calibrate   --max-unknown-far 0.01   --max-known-false-execution 0.01
```

校准不会重新运行模型，只读取：

```text
outputs/fsc/valid_scores.csv
```

并搜索：

```text
min_score
min_margin
```

判定规则：

```text
top1_score < min_score
→ NO_MATCH

top1_score ≥ min_score 且 margin < min_margin
→ AMBIGUOUS

否则
→ MATCH
```

输出：

```text
outputs/fsc/thresholds.json
outputs/fsc/valid_metrics.json
```

## 5. Test 集评估

完整运行：

```bash
python scripts/fsc_experiment.py evaluate-test
```

小规模检查：

```bash
python scripts/fsc_experiment.py evaluate-test   --known-limit 20   --unknown-limit 100
```

Test 阶段只使用 validation 得到的阈值，不能重新调参。

输出：

```text
outputs/fsc/test_scores.csv
outputs/fsc/test_metrics.json
```

---

# 二、ASR Baseline 实验

## 6. 实验流程

```text
音频
→ faster-whisper transcript
→ 文本归一化
→ 与 8 个命令做字符级 Levenshtein 相似度
→ Top-1 / Top-2
→ score / margin
→ rejection
```

相似度：

```text
similarity
= 1 - edit_distance / max(text_length)
```

该 baseline 应命名为：

```text
Whisper + normalized character edit-distance grounding
```

## 7. 单元测试

```bash
pytest -q tests/test_06_asr_fsc_experiment.py
```

该测试不加载真实 Whisper，主要检查：

```text
文本归一化
Levenshtein distance
文本相似度
Top-1 / Top-2 排名
model slug
异常输入
```

## 8. small.en Validation

CPU：

```bash
python scripts/asr_fsc_experiment.py score-valid   --model small.en   --device cpu   --compute-type int8
```

GPU：

```bash
python scripts/asr_fsc_experiment.py score-valid   --model small.en   --device cuda   --compute-type float16
```

小规模 smoke test：

```bash
python scripts/asr_fsc_experiment.py score-valid   --model small.en   --device cpu   --compute-type int8   --known-limit 20   --unknown-limit 100
```

完整 validation 当前约为：

```text
120 known
2998 unknown
3118 total
```

CPU 顺序推理可能需要约 50–60 分钟。

输出：

```text
outputs/fsc/asr/small_en/valid_scores.csv
```

字段：

```text
audio_path
sample_type
expected_text
transcript
normalized_transcript
top1_text
top1_score
top2_text
top2_score
margin
top1_correct
exact_match
audio_duration_sec
transcription_time_sec
matching_time_sec
total_time_sec
rtf
```

## 9. small.en 校准

```bash
python scripts/asr_fsc_experiment.py calibrate   --model small.en   --device cpu   --compute-type int8
```

注意：

```text
calibrate 不运行 Whisper
calibrate 不需要 GPU
device / compute-type 主要用于记录元数据
```

输出：

```text
outputs/fsc/asr/small_en/thresholds.json
outputs/fsc/asr/small_en/valid_metrics.json
```

ASR 必须独立校准阈值，不能复用 PhonoCommand 的阈值。

## 10. small.en Test

CPU：

```bash
python scripts/asr_fsc_experiment.py evaluate-test   --model small.en   --device cpu   --compute-type int8
```

GPU：

```bash
python scripts/asr_fsc_experiment.py evaluate-test   --model small.en   --device cuda   --compute-type float16
```

必须先存在：

```text
outputs/fsc/asr/small_en/thresholds.json
```

输出：

```text
outputs/fsc/asr/small_en/test_scores.csv
outputs/fsc/asr/small_en/test_metrics.json
```

---

# 三、large-v3-turbo 实验

## 11. Validation

```bash
python scripts/asr_fsc_experiment.py score-valid   --model large-v3-turbo   --device cuda   --compute-type float16
```

## 12. 独立校准

```bash
python scripts/asr_fsc_experiment.py calibrate   --model large-v3-turbo   --device cuda   --compute-type float16
```

不能复用 `small.en` 的阈值。

## 13. Test

```bash
python scripts/asr_fsc_experiment.py evaluate-test   --model large-v3-turbo   --device cuda   --compute-type float16
```

输出：

```text
outputs/fsc/asr/large_v3_turbo/
├── valid_scores.csv
├── thresholds.json
├── valid_metrics.json
├── test_scores.csv
└── test_metrics.json
```

---

# 四、推荐完整运行顺序

## 14. PhonoCommand

```bash
python scripts/fsc_experiment.py score-valid
python scripts/fsc_experiment.py calibrate
python scripts/fsc_experiment.py evaluate-test
```

## 15. ASR small.en

```bash
python scripts/asr_fsc_experiment.py score-valid   --model small.en   --device cuda   --compute-type int8

python scripts/asr_fsc_experiment.py calibrate   --model small.en   --device cuda   --compute-type int8

python scripts/asr_fsc_experiment.py evaluate-test   --model small.en   --device cuda   --compute-type int8
```

## 16. ASR large-v3-turbo

```bash
python scripts/asr_fsc_experiment.py score-valid   --model large-v3-turbo   --device cuda   --compute-type float16

python scripts/asr_fsc_experiment.py calibrate   --model large-v3-turbo   --device cuda   --compute-type float16

python scripts/asr_fsc_experiment.py evaluate-test   --model large-v3-turbo   --device cuda   --compute-type float16
```

---

# 五、论文比较指标

## 17. 准确率与安全性

重点比较：

```text
Known command accuracy
Known rejection rate
Known wrong execution rate
Unknown false acceptance rate
Unknown rejection rate
Accepted-sample precision
Overall decision accuracy
```

控制系统中最关键的是：

```text
Known wrong execution rate
Unknown false acceptance rate
```

因为错误执行通常比拒绝执行更危险。

## 18. 效率指标

ASR CSV 已记录：

```text
transcription_time_sec
matching_time_sec
total_time_sec
rtf
```

后续建议补充：

```text
Mean latency
Median latency
P95 latency
Mean RTF
Model loading time
Peak RAM
Peak VRAM
Model size
```

不同硬件上的时间不能直接做严格比较。

例如：

```text
PhonoCommand 在 CPU
large-v3-turbo 在 GPU
```

可以分别报告，但不能直接声称某一模型更快。

---

# 六、结果目录

```text
outputs/fsc/
├── commands.json
├── valid_scores.csv
├── thresholds.json
├── valid_metrics.json
├── test_scores.csv
├── test_metrics.json
└── asr/
    ├── small_en/
    │   ├── valid_scores.csv
    │   ├── thresholds.json
    │   ├── valid_metrics.json
    │   ├── test_scores.csv
    │   └── test_metrics.json
    └── large_v3_turbo/
        ├── valid_scores.csv
        ├── thresholds.json
        ├── valid_metrics.json
        ├── test_scores.csv
        └── test_metrics.json
```

---

# 七、常见问题

## 19. ASR Validation 为什么很慢？

当前脚本对 3118 条音频逐条执行：

```text
加载音频
→ Whisper 推理
→ 文本匹配
→ 下一条
```

CPU `small.en + int8 + beam_size=5` 大约每条 1 秒，完整运行约 50–60 分钟。

## 20. calibrate 做什么？

calibrate 不训练模型，也不重新运行音频。

它读取：

```text
valid_scores.csv
```

然后搜索最适合的：

```text
min_score
min_margin
```

## 21. 为什么每个模型都要单独校准？

因为不同系统的分数分布不同：

```text
PhonoCommand cosine similarity
small.en 的 Levenshtein similarity
large-v3-turbo 的 Levenshtein similarity
```

因此不能共享阈值。

## 22. Ctrl+C 后会保存吗？

当前脚本通常在全部样本完成后才写入 CSV。

中途按 `Ctrl+C` 可能丢失本次进度。长实验前建议加入：

```text
定期 checkpoint
断点续跑
已完成样本跳过
```

---

# 八、论文中的实验命名

建议统一写作：

```text
PhonoCommand / CLAP-IPA direct phonetic grounding

Whisper small.en
+ normalized character edit-distance grounding

Whisper large-v3-turbo
+ normalized character edit-distance grounding
```

研究问题可以表述为：

```text
在固定命令控制和开放集拒识任务中，
直接音频—音素匹配方法与 ASR—文本匹配方法，
在准确率、安全性和计算成本之间有何差异？
```



