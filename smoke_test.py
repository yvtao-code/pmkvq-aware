import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from pm_kvq.utils.chatbot import chat

# 1. 修正后的模型绝对路径
model_path = "/root/autodl-tmp/DeepSeek-R1-Distill-Llama-8B"

if not os.path.exists(model_path):
    print(f"❌ 错误: 路径仍然找不到 -> {model_path}")
    print(f"请检查 /root/autodl-tmp/ 下的文件夹名称。")
    exit(1)

print(f">>> 路径校验成功，正在加载 DeepSeek-R1-Distill-Llama-8B...")

try:
    # 加载 Tokenizer 和 Model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True
    )

    # 2. 设置测试参数
    # DeepSeek-R1 Distill 建议 Budget 设在 1.5 - 2.0 观察其思维链（CoT）是否受损
    test_config = {
        "kv_budget": 2.0,
        "n_init_kv_bits": 16,
        "progressive_policy": "importance",
        "max_new_tokens": 100,  # 给一点长度观察输出稳定性
        "print_response": True
    }

    # 3. 执行测试
    print("\n" + "="*40)
    print("--- [PM-KVQ SMOKE TEST START] ---")
    print("="*40)
    
    # 强制 Llama-8B 结构走 eager 模式
    model.config._attn_implementation = "eager"
    
    # 测试问题：简单的逻辑问题看 CoT 是否乱码
    prompt = "If I have 3 apples and you give me 2 more, how many do I have? Explain briefly."
    
    response = chat(model, tokenizer, prompt, **test_config)
    
    print("\n" + "="*40)
    print("--- [SMOKE TEST SUCCESSFUL] ---")
    print("="*40)

except Exception as e:
    print("\n" + "!"*40)
    print(f"--- [SMOKE TEST FAILED] ---")
    import traceback
    traceback.print_exc()
    print("!"*40)
