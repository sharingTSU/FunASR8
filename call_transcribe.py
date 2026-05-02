#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import sys
import os
import argparse

FUNASR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FunASR8")
sys.path.insert(0, FUNASR_ROOT)

from funasr import AutoModel

def main():
    parser = argparse.ArgumentParser(description='FunASR 热词测试脚本')
    parser.add_argument('--audio', type=str, 
                        default="https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
                        help='音频文件路径或URL (默认使用官方示例音频)')
    parser.add_argument('--hotwords', type=str, 
                        default="阿里巴巴 达摩院 魔搭 语音识别 ASR FunASR",
                        help='热词列表（空格分隔）')
    parser.add_argument('--model', type=str,
                        default="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                        help='模型名称')
    parser.add_argument('--device', type=str, default="cpu", help='设备: cpu 或 cuda')
    args = parser.parse_args()
    
    print("=" * 70)
    print("FunASR 热词测试")
    print("=" * 70)
    print()
    print(f"模型: {args.model}")
    print(f"音频: {args.audio}")
    print(f"热词: {args.hotwords}")
    print(f"设备: {args.device}")
    print()
    print("-" * 70)
    print()
    
    print("正在加载模型...")
    model = AutoModel(
        model=args.model,
        model_revision="v2.0.4",
        device=args.device,
        ncpu=4,
        disable_update=True,
    )
    print("模型加载完成!")
    print()
    
    print("=" * 70)
    print("测试 1: 不带热词的识别")
    print("=" * 70)
    results_no_hotword = model.generate(
        input=args.audio,
        batch_size=1,
    )
    print(f"识别结果: {results_no_hotword}")
    if results_no_hotword and 'text' in results_no_hotword[0]:
        print(f"识别文本: {results_no_hotword[0]['text']}")
    print()
    
    print("=" * 70)
    print("测试 2: 带热词的识别")
    print("=" * 70)
    print(f"使用热词: '{args.hotwords}'")
    print()
    
    results_with_hotword = model.generate(
        input=args.audio,
        hotword=args.hotwords,
        batch_size=1,
    )
    print(f"识别结果: {results_with_hotword}")
    if results_with_hotword and 'text' in results_with_hotword[0]:
        print(f"识别文本: {results_with_hotword[0]['text']}")
    print()
    
    print("=" * 70)
    print("对比总结")
    print("=" * 70)
    
    text_no = results_no_hotword[0].get('text', '') if results_no_hotword else ''
    text_with = results_with_hotword[0].get('text', '') if results_with_hotword else ''
    
    print(f"不带热词: {text_no}")
    print(f"带热词  : {text_with}")
    
    hotword_list = args.hotwords.split()
    print()
    print("热词出现情况:")
    for hw in hotword_list:
        in_no = hw in text_no
        in_with = hw in text_with
        status = "✓ 热词增强后出现" if (in_with and not in_no) else \
                 "✓ 两种情况都出现" if (in_with and in_no) else \
                 "✗ 未出现"
        print(f"  {hw}: {status}")
    
    print()
    print("=" * 70)
    print("提示: 热词功能会增强指定词汇的识别概率")
    print("=" * 70)

if __name__ == "__main__":
    main()
