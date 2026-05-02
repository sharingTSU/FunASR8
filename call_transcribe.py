#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import sys
import os

FUNASR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FunASR8")
sys.path.insert(0, FUNASR_ROOT)

from funasr import AutoModel

def main():
    model = AutoModel(
        model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        model_revision="v2.0.4",
        device="cpu",
        ncpu=4,
    )
    
    audio_file = os.path.join(FUNASR_ROOT, "runtime", "funasr_api", "asr_example.wav")
    
    if not os.path.exists(audio_file):
        print(f"音频文件不存在: {audio_file}")
        print("使用测试热词列表（实际推理可能需要真实音频）")
        print("=" * 60)
    
    hotwords = ["阿里巴巴", "达摩院", "语音识别", "FunASR", "热词"]
    hotword_str = " ".join(hotwords)
    
    print(f"测试热词列表: {hotwords}")
    print(f"热词字符串: '{hotword_str}'")
    print("=" * 60)
    
    if os.path.exists(audio_file):
        results = model.generate(
            input=audio_file,
            hotword=hotword_str,
            batch_size=1,
        )
        print(f"识别结果: {results}")
    else:
        print("跳过实际推理（缺少音频文件），热词数据流追踪将在 trace_hotwords.py 中演示")

if __name__ == "__main__":
    main()
