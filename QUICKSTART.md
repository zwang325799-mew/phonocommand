# PhonoCommand 快速入门

本文档提供了一个关于如何使用 `phonocommand` 库的快速、轻量级的指南。

## 1. 安装

首先，请确保您已经通过 `pip` 安装了 `phonocommand` 包。在您的项目根目录下运行：

```bash
pip install .
```

## 2. 基本用法

以下是一个完整的示例，展示了如何初始化识别器、加载音频并进行命令匹配。

```python
import numpy as np
from scipy.io import wavfile
from phonocommand import PhonoCommand, RejectionConfig, MatchStatus

# --- 1. 定义你的命令 ---
# 你可以定义一个简单的字符串列表。
my_commands = [
    "go in",
    "scope look left",
]

# --- 2. 配置拒识策略 (可选但推荐) ---
# RejectionConfig 用于区分已知命令和未知语音/噪声。
# - min_score: 候选命令的最低分数阈值。低于此分数的将被视为 NO_MATCH。
# - min_margin: 最佳和次佳候选命令之间的最小分数差距。低于此差距的将被视为 AMBIGUOUS。
#
# 这些值需要根据你的具体命令集和使用场景进行校准。
# 以下是一个示例值。
rejection_config = RejectionConfig(min_score=0.42, min_margin=0.10)

# --- 3. 初始化 PhonoCommand ---
# 在初始化时传入命令列表和拒识配置。
try:
    recognizer = PhonoCommand(
        commands=my_commands,
        rejection=rejection_config
    )
    print("PhonoCommand 初始化成功。")
except Exception as e:
    print(f"初始化失败: {e}")
    exit()

# --- 4. 加载并处理音频 ---
# PhonoCommand 需要音频数据 (numpy 数组) 和采样率。
try:
    # 假设 go_in.wav 是一个采样率为 16000 Hz 的单声道 WAV 文件。
    sample_rate, audio_data = wavfile.read("data/samples/go_in.wav")
    print(f"成功加载音频文件，采样率: {sample_rate}, 数据长度: {len(audio_data)}")
except FileNotFoundError:
    print("错误: 音频文件 'data/samples/go_in.wav' 未找到。")
    # 创建一个虚拟的静音音频用于演示
    sample_rate = 16000
    audio_data = np.zeros(sample_rate, dtype=np.int16)
    print("使用虚拟静音音频进行演示。")
except Exception as e:
    print(f"加载音频失败: {e}")
    exit()


# --- 5. 进行匹配 ---
# 调用 match() 方法来获取最佳匹配结果。
result = recognizer.match(audio_data, sample_rate=sample_rate)


# --- 6. 解读结果 ---
if result:
    print("\n--- 识别结果 ---")
    print(f"状态: {result.status}")
    print(f"分数: {result.score:.4f}")

    if result.status == MatchStatus.MATCH:
        # 匹配成功
        print(f"识别到的命令: '{result.text}'")
        print(f"匹配到的具体说法: '{result.matched_text}'")
        print(f"命令详情: {result.command}")
    elif result.status == MatchStatus.NO_MATCH:
        # 分数过低被拒绝
        print("原因: 最佳候选命令的分数低于阈值 (min_score)。")
        print(f"最佳候选: '{result.candidate_text}' (分数: {result.score:.4f})")
    elif result.status == MatchStatus.AMBIGUOUS:
        # 模糊不清被拒绝
        print("原因: 最佳和次佳候选命令之间的分数差距过小 (min_margin)。")
        print(f"最佳候选: '{result.candidate_text}' (分数: {result.score:.4f})")
        print(f"次佳分数: {result.second_score:.4f}")
        print(f"分数差距 (Margin): {result.margin:.4f}")
else:
    print("识别失败，没有返回结果。")

```

### 如何运行示例

1.  将以上代码保存为 `example.py`。
2.  确保您有一个名为 `data/samples/go_in.wav` 的音频文件，或者代码将自动使用静音数据进行演示。
3.  运行脚本：`python example.py`。

这个简单的流程展示了 `phonocommand` 的核心功能，您可以基于此构建更复杂的应用。
