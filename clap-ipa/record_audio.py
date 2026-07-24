from __future__ import annotations

from pathlib import Path
from datetime import datetime

import gradio as gr
import librosa
import soundfile as sf


OUTPUT_DIR = Path("recordings")
OUTPUT_DIR.mkdir(exist_ok=True)


def save_recording(audio_path: str | None) -> tuple[str | None, str]:
    if not audio_path:
        return None, "没有收到录音。"

    audio, _ = librosa.load(
        audio_path,
        sr=16000,
        mono=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"recording_{timestamp}.wav"

    sf.write(
        output_path,
        audio,
        16000,
        subtype="PCM_16",
    )

    duration = len(audio) / 16000

    return str(output_path), (
        f"已保存到：{output_path}\n"
        f"采样率：16000 Hz\n"
        f"时长：{duration:.2f} 秒"
    )


with gr.Blocks() as demo:
    gr.Markdown("# CLAP-IPA 录音测试")

    microphone = gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="点击麦克风开始录音",
    )

    save_button = gr.Button("保存为 16 kHz WAV")
    saved_audio = gr.Audio(label="转换后的录音")
    status = gr.Textbox(label="状态")

    save_button.click(
        save_recording,
        inputs=microphone,
        outputs=[saved_audio, status],
    )


demo.launch(
    server_name="127.0.0.1",
    server_port=7860,
)
