#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import sys
import os
import argparse

FUNASR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FunASR8")
sys.path.insert(0, FUNASR_ROOT)

sys.path.insert(0, os.path.join(FUNASR_ROOT, "runtime", "python", "onnxruntime"))

class FunASRTranscriber:
    def __init__(self, model_name=None, use_onnx=False, device="cpu"):
        self.use_onnx = use_onnx
        self.model_name = model_name
        self.device = device
        self.model = None
        self._load_model()
    
    def _load_model(self):
        if self.use_onnx:
            from funasr_onnx import SeacoParaformer
            print(f"正在加载 ONNX 模型: {self.model_name}")
            self.model = SeacoParaformer(self.model_name, batch_size=1)
        else:
            from funasr import AutoModel
            print(f"正在加载 PyTorch 模型: {self.model_name}")
            self.model = AutoModel(
                model=self.model_name,
                model_revision="v2.0.4",
                device=self.device,
                ncpu=4,
                disable_update=True,
            )
    
    def transcribe(self, audio, hotwords=None, **kwargs):
        if self.use_onnx:
            if hotwords is not None:
                if isinstance(hotwords, list):
                    hotwords_str = " ".join(hotwords)
                else:
                    hotwords_str = str(hotwords)
                return self.model(audio, hotwords=hotwords_str)
            else:
                return self.model(audio)
        else:
            if hotwords is not None:
                if isinstance(hotwords, list):
                    hotwords_str = " ".join(hotwords)
                else:
                    hotwords_str = str(hotwords)
                return self.model.generate(input=audio, hotword=hotwords_str, **kwargs)
            else:
                return self.model.generate(input=audio, **kwargs)


def main():
    parser = argparse.ArgumentParser(description='FunASR 热词测试脚本')
    parser.add_argument('--audio', type=str, 
                        default="https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
                        help='音频文件路径或URL')
    parser.add_argument('--hotwords', type=str, nargs='*',
                        default=["阿里巴巴", "达摩院", "魔搭", "语音识别", "ASR"],
                        help='热词列表 (list[str])')
    parser.add_argument('--model', type=str,
                        default="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                        help='模型名称')
    parser.add_argument('--onnx', action='store_true',
                        help='使用 ONNX Runtime 模式')
    parser.add_argument('--device', type=str, default="cpu", help='设备: cpu 或 cuda')
    parser.add_argument('--no-hotword', action='store_true',
                        help='不使用热词（对比测试）')
    args = parser.parse_args()
    
    print("=" * 70)
    print("FunASR Transcribe API 测试")
    print("=" * 70)
    print()
    print(f"模式: {'ONNX Runtime' if args.onnx else 'PyTorch'}")
    print(f"模型: {args.model}")
    print(f"音频: {args.audio}")
    print(f"热词: {args.hotwords if not args.no_hotword else '不使用'}")
    print(f"设备: {args.device}")
    print()
    print("-" * 70)
    print()
    
    transcriber = FunASRTranscriber(
        model_name=args.model,
        use_onnx=args.onnx,
        device=args.device
    )
    print("模型加载完成!")
    print()
    
    if not args.no_hotword:
        print("=" * 70)
        print("测试 1: 不带热词的识别")
        print("=" * 70)
        results_no_hotword = transcriber.transcribe(args.audio, hotwords=None)
        print(f"识别结果: {results_no_hotword}")
        print()
    
    print("=" * 70)
    print(f"测试 2: 带热词的识别 (hotwords={args.hotwords})")
    print("=" * 70)
    print(f"调用方式: model.transcribe(audio, hotwords={args.hotwords})")
    print()
    
    results_with_hotword = transcriber.transcribe(args.audio, hotwords=args.hotwords)
    print(f"识别结果: {results_with_hotword}")
    print()
    
    if not args.no_hotword:
        print("=" * 70)
        print("对比总结")
        print("=" * 70)
        
        def extract_text(results):
            if not results:
                return ""
            if isinstance(results, list):
                result = results[0]
            else:
                result = results
            if 'text' in result:
                return result['text']
            elif 'preds' in result:
                return result['preds']
            return str(result)
        
        text_no = extract_text(results_no_hotword) if not args.no_hotword else ""
        text_with = extract_text(results_with_hotword)
        
        print(f"不带热词: {text_no}")
        print(f"带热词  : {text_with}")
        
        print()
        print("热词出现情况:")
        for hw in args.hotwords:
            in_no = hw in text_no
            in_with = hw in text_with
            status = "✓ 热词增强后出现" if (in_with and not in_no) else \
                     "✓ 两种情况都出现" if (in_with and in_no) else \
                     "✗ 未出现"
            print(f"  {hw}: {status}")
    
    print()
    print("=" * 70)
    print("API 说明:")
    print("=" * 70)
    print()
    print("调用方式:")
    print("  model.transcribe(audio, hotwords=['热词1', '热词2', ...])")
    print()
    print("参数说明:")
    print("  - audio: 音频文件路径、URL 或 numpy 数组")
    print("  - hotwords: 热词列表 (list[str])，可选")
    print()
    print("内部实现:")
    print("  - PyTorch 模式: hotwords list -> hotword str -> model.generate()")
    print("  - ONNX 模式: hotwords list -> hotwords str -> model.__call__()")
    print()

if __name__ == "__main__":
    main()
