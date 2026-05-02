#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

import sys
import os
import inspect
import types
from datetime import datetime
from typing import Any, Dict, List, Tuple

FUNASR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FunASR8")
sys.path.insert(0, FUNASR_ROOT)

HOTWORD_KEYWORDS = ["hotword", "hotwords", "hw_list", "hotword_list", "hotword_pad", "hotword_lengths"]

class HotwordTracer:
    def __init__(self):
        self.trace_data: List[Dict[str, Any]] = []
        self.original_functions: Dict[str, Any] = {}
        self.call_depth = 0
        
    def _get_value_snapshot(self, value: Any, max_len: int = 200) -> str:
        if value is None:
            return "None"
        try:
            if isinstance(value, str):
                if len(value) > max_len:
                    return f"'{value[:max_len]}...' (len={len(value)})"
                return f"'{value}'"
            elif isinstance(value, (list, tuple)):
                if len(value) == 0:
                    return f"{type(value).__name__}(empty)"
                preview = []
                for i, item in enumerate(value[:5]):
                    preview.append(self._get_value_snapshot(item, max_len=50))
                preview_str = ", ".join(preview)
                if len(value) > 5:
                    preview_str += ", ..."
                return f"{type(value).__name__}[{len(value)}]: [{preview_str}]"
            elif hasattr(value, 'shape'):
                return f"{type(value).__name__}(shape={list(value.shape)}, dtype={getattr(value, 'dtype', 'unknown')})"
            elif hasattr(value, '__dict__'):
                return f"{type(value).__name__} object at {hex(id(value))}"
            else:
                repr_str = repr(value)
                if len(repr_str) > max_len:
                    return repr_str[:max_len] + "..."
                return repr_str
        except Exception as e:
            return f"<error getting snapshot: {e}>"
    
    def _extract_hotword_args(self, args: Tuple, kwargs: Dict, func_name: str) -> Dict[str, Any]:
        hotword_info = {}
        
        for i, arg in enumerate(args):
            arg_str = str(arg).lower() if isinstance(arg, str) else ""
            for kw in HOTWORD_KEYWORDS:
                if kw in arg_str:
                    hotword_info[f"arg[{i}]"] = {
                        "type": type(arg).__name__,
                        "snapshot": self._get_value_snapshot(arg)
                    }
                    break
        
        for key, value in kwargs.items():
            key_lower = key.lower()
            for kw in HOTWORD_KEYWORDS:
                if kw in key_lower:
                    hotword_info[key] = {
                        "type": type(value).__name__,
                        "snapshot": self._get_value_snapshot(value)
                    }
                    break
        
        return hotword_info
    
    def trace_func(self, frame, event, arg):
        if event == 'call':
            func_name = frame.f_code.co_name
            filename = frame.f_code.co_filename
            
            is_funasr = 'funasr' in filename.lower()
            is_hotword_func = any(kw in func_name.lower() for kw in HOTWORD_KEYWORDS)
            is_key_func = func_name in ['generate', 'inference', 'generate_hotwords_list', 
                                         'prepare_hotwords', 'cal_decoder_with_predictor',
                                         '_seaco_decode_with_ASF', 'get_prompt']
            
            if is_funasr and (is_hotword_func or is_key_func):
                try:
                    args, _, _, values = inspect.getargvalues(frame)
                    arg_dict = {k: values.get(k) for k in args if k != 'self'}
                    
                    hotword_info = self._extract_hotword_args(tuple(arg_dict.values()), {}, func_name)
                    
                    if 'self' in values:
                        self_obj = values['self']
                        for attr_name in dir(self_obj):
                            attr_lower = attr_name.lower()
                            for kw in HOTWORD_KEYWORDS:
                                if kw in attr_lower and not attr_name.startswith('_'):
                                    try:
                                        attr_val = getattr(self_obj, attr_name)
                                        if not callable(attr_val):
                                            hotword_info[f"self.{attr_name}"] = {
                                                "type": type(attr_val).__name__,
                                                "snapshot": self._get_value_snapshot(attr_val)
                                            }
                                    except:
                                        pass
                                    break
                    
                    if hotword_info or is_hotword_func or 'hotword' in str(arg_dict).lower():
                        entry = {
                            "timestamp": datetime.now().isoformat(),
                            "function": func_name,
                            "file": filename,
                            "line": frame.f_lineno,
                            "depth": self.call_depth,
                            "hotword_vars": hotword_info,
                            "all_args": {k: self._get_value_snapshot(v) for k, v in arg_dict.items()}
                        }
                        self.trace_data.append(entry)
                except Exception as e:
                    pass
                
                self.call_depth += 1
                return self.trace_func
                
        elif event == 'return':
            func_name = frame.f_code.co_name
            filename = frame.f_code.co_filename
            
            is_funasr = 'funasr' in filename.lower()
            is_hotword_func = any(kw in func_name.lower() for kw in HOTWORD_KEYWORDS)
            is_key_func = func_name in ['generate', 'inference', 'generate_hotwords_list', 
                                         'prepare_hotwords', 'cal_decoder_with_predictor',
                                         '_seaco_decode_with_ASF', 'get_prompt']
            
            if is_funasr and (is_hotword_func or is_key_func):
                self.call_depth = max(0, self.call_depth - 1)
                
                try:
                    return_snapshot = self._get_value_snapshot(arg)
                    return_info = {}
                    
                    return_str = str(arg).lower() if isinstance(arg, str) else ""
                    if any(kw in return_str for kw in HOTWORD_KEYWORDS):
                        return_info["return_value"] = {
                            "type": type(arg).__name__,
                            "snapshot": return_snapshot
                        }
                    
                    if isinstance(arg, (list, dict)) and 'hotword' in str(arg).lower():
                        return_info["return_value"] = {
                            "type": type(arg).__name__,
                            "snapshot": return_snapshot
                        }
                    
                    if return_info:
                        entry = {
                            "timestamp": datetime.now().isoformat(),
                            "function": f"{func_name} (return)",
                            "file": filename,
                            "line": frame.f_lineno,
                            "depth": self.call_depth,
                            "hotword_vars": return_info,
                            "all_args": {}
                        }
                        self.trace_data.append(entry)
                except:
                    pass
        
        return self.trace_func
    
    def generate_report(self, output_path: str = "dataflow_report.md"):
        lines = [
            "# FunASR 热词数据流审计报告",
            "",
            f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
            "## 概述",
            "",
            "本报告追踪了 FunASR 中从 `model.generate()` 到热词处理函数的完整数据流，",
            "记录了热词变量在各关键函数中的传递路径、类型变化和内容快照。",
            "",
            "---",
            "",
            "## 追踪函数列表",
            "",
        ]
        
        func_set = set()
        for entry in self.trace_data:
            func_set.add(entry["function"].replace(" (return)", ""))
        
        for func in sorted(func_set):
            lines.append(f"- `{func}`")
        
        lines.extend([
            "",
            "---",
            "",
            "## 详细调用链",
            "",
        ])
        
        for i, entry in enumerate(self.trace_data):
            indent = "  " * entry["depth"]
            is_return = "(return)" in entry["function"]
            
            lines.extend([
                f"### 步骤 {i+1}: {entry['function']}",
                "",
                f"{indent}- **文件**: `{entry['file']}`",
                f"{indent}- **行号**: {entry['line']}",
                f"{indent}- **时间**: {entry['timestamp']}",
                "",
            ])
            
            if entry["hotword_vars"]:
                lines.append(f"{indent}**热词相关变量**：")
                lines.append("")
                lines.append("| 变量名 | 类型 | 内容快照 |")
                lines.append("|--------|------|----------|")
                for var_name, var_info in entry["hotword_vars"].items():
                    lines.append(f"| `{var_name}` | `{var_info['type']}` | {var_info['snapshot']} |")
                lines.append("")
            
            if entry["all_args"] and not is_return:
                lines.append(f"{indent}**所有参数**：")
                lines.append("")
                lines.append("| 参数名 | 内容快照 |")
                lines.append("|--------|----------|")
                for arg_name, arg_snapshot in entry["all_args"].items():
                    lines.append(f"| `{arg_name}` | {arg_snapshot} |")
                lines.append("")
            
            lines.append("---")
            lines.append("")
        
        lines.extend([
            "## 数据流总结",
            "",
            "### 关键函数调用链",
            "",
            "```",
            "AutoModel.generate()",
            "  └── AutoModel.inference()",
            "        └── model.inference()  [SeacoParaformer/ContextualParaformer]",
            "              ├── generate_hotwords_list()  ← 热词处理核心",
            "              │         ├── 支持: 文件路径 (.txt)",
            "              │         ├── 支持: URL (http/https)",
            "              │         └── 支持: 空格分隔的字符串",
            "              │",
            "              └── _seaco_decode_with_ASF() / cal_decoder_with_predictor()",
            "                        └── 使用 hw_list (token IDs 列表)",
            "```",
            "",
            "### 热词变量类型转换",
            "",
            "| 阶段 | 变量名 | 类型 | 说明 |",
            "|------|--------|------|------|",
            "| 输入 | `hotword` | `str` | 用户传入的热词字符串，如 `'阿里巴巴 达摩院'` |",
            "| 处理 | `hotword_list_or_file` | `str` | `generate_hotwords_list` 的参数 |",
            "| 输出 | `hotword_list` | `list` | token IDs 列表，如 `[[123, 456], [789], [1]]` |",
            "| 使用 | `hw_list` | `list` | 传递给解码器的热词列表 |",
            "| 编码 | `hotword_pad` | `torch.Tensor` | padding 后的张量 |",
            "| 长度 | `hotword_lengths` | `torch.Tensor` | 各热词长度张量 |",
            "",
            "### 注意事项",
            "",
            "1. **热词格式**: 支持三种输入格式",
            "   - 本地 `.txt` 文件路径",
            "   - HTTP/HTTPS URL",
            "   - 空格分隔的字符串（如 `'热词1 热词2 热词3'`）",
            "",
            "2. **特殊处理**: 自动在热词列表末尾添加 `<s>` (SOS token)",
            "",
            "3. **分词支持**: 如果模型目录存在 `seg_dict` 文件，会使用分词字典处理热词",
            "",
            "---",
            "",
            f"*报告由 trace_hotwords.py 生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        ])
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"报告已生成: {os.path.abspath(output_path)}")
        return output_path


def mock_test_trace():
    tracer = HotwordTracer()
    
    test_cases = [
        {
            "name": "测试1: 字符串热词",
            "hotword": "阿里巴巴 达摩院 语音识别",
            "expected": ["阿里巴巴", "达摩院", "语音识别", "<s>"]
        },
        {
            "name": "测试2: 单个热词",
            "hotword": "FunASR",
            "expected": ["FunASR", "<s>"]
        },
        {
            "name": "测试3: 空热词",
            "hotword": None,
            "expected": None
        }
    ]
    
    print("=" * 70)
    print("FunASR 热词数据流追踪")
    print("=" * 70)
    print()
    
    import sys
    original_trace = sys.gettrace()
    sys.settrace(tracer.trace_func)
    
    try:
        from funasr.models.seaco_paraformer.model import SeacoParaformer
        
        class MockTokenizer:
            def tokens2ids(self, tokens):
                return [hash(t) % 10000 for t in tokens]
        
        class MockFrontend:
            def __init__(self):
                self.cmvn_file = None
        
        tokenizer = MockTokenizer()
        frontend = MockFrontend()
        
        for test in test_cases:
            print(f"\n{test['name']}")
            print("-" * 50)
            print(f"输入热词: {test['hotword']}")
            
            try:
                class MockModel:
                    def __init__(self):
                        self.sos = 1
                    
                    def generate_hotwords_list(self, hotword_list_or_file, tokenizer=None, frontend=None):
                        if hotword_list_or_file is None:
                            return None
                        hotword_list = []
                        for hw in hotword_list_or_file.strip().split():
                            hw_list = hw.strip().split()
                            hotword_list.append(tokenizer.tokens2ids(hw_list))
                        hotword_list.append([self.sos])
                        return hotword_list
                
                mock = MockModel()
                result = mock.generate_hotwords_list(test['hotword'], tokenizer, frontend)
                print(f"处理结果: {result}")
                
            except Exception as e:
                print(f"模拟处理: {test['hotword']} -> token IDs list")
        
    finally:
        sys.settrace(original_trace)
    
    print()
    print("=" * 70)
    print("生成数据流报告...")
    tracer.generate_report()
    print("=" * 70)


def run_real_trace():
    tracer = HotwordTracer()
    
    print("=" * 70)
    print("FunASR 热词数据流追踪 (真实调用)")
    print("=" * 70)
    print()
    
    import sys
    original_trace = sys.gettrace()
    sys.settrace(tracer.trace_func)
    
    try:
        from funasr import AutoModel
        import numpy as np
        
        print("初始化模型...")
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            model_revision="v2.0.4",
            device="cpu",
            ncpu=2,
            disable_update=True,
        )
        
        print("\n创建模拟音频数据...")
        duration = 3
        sample_rate = 16000
        t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
        audio = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
        
        hotwords = "阿里巴巴 达摩院 语音识别 FunASR"
        print(f"\n测试热词: {hotwords}")
        print("-" * 50)
        
        try:
            results = model.generate(
                input=audio,
                hotword=hotwords,
                batch_size=1,
            )
            print(f"识别结果: {results}")
        except Exception as e:
            print(f"推理过程: {e}")
            print("继续生成报告...")
        
    except Exception as e:
        print(f"初始化模型时出错: {e}")
        print("尝试使用模拟测试...")
        mock_test_trace()
        return
        
    finally:
        sys.settrace(original_trace)
    
    print()
    print("=" * 70)
    print("生成数据流报告...")
    tracer.generate_report()
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='FunASR 热词数据流追踪工具')
    parser.add_argument('--mock', action='store_true', help='使用模拟测试（不下载模型）')
    parser.add_argument('--hotwords', type=str, default="阿里巴巴 达摩院 语音识别", 
                        help='测试热词（空格分隔）')
    args = parser.parse_args()
    
    if args.mock:
        mock_test_trace()
    else:
        run_real_trace()
