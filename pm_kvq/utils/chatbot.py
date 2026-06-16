import torch
from copy import deepcopy
from pm_kvq.quantization.methods.pm_kvq.progressive.importance_schedule import reset_entropy_state

DEFAULT_GENERATION_KWARGS = {"max_new_tokens": 8192, "do_sample": False, "temperature": None, "top_p": None}

def get_vram_pressure():
    if not torch.cuda.is_available(): return 0.0
    device = torch.cuda.current_device()
    return torch.cuda.memory_allocated(device) / torch.cuda.get_device_properties(device).total_memory

def chat(model, tokenizer, text, print_response=False, return_len=False, **kwargs):
    # 1. 顶部初始化，杜绝 NameError
    response = ""
    length = 0
    
    # 2. 注入显存压力信号
    model.config.vram_pressure = get_vram_pressure()
    
    gen_kwargs = deepcopy(DEFAULT_GENERATION_KWARGS)
    gen_kwargs.update(kwargs)
    _attach_pm_kvq_logits_processor(model, gen_kwargs)

    try:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        input_ids = inputs.input_ids
        
        # 3. 显式传入 attention_mask 解决 pad_token 警告
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=inputs.attention_mask if "attention_mask" in inputs else None,
            **gen_kwargs
        )
        
        response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        length = len(outputs[0])
        
        if print_response:
            print(response)

    except Exception as e:
        print(f"\n[Chat Error] {e}")
        response = f"Error: {e}"
        length = 0

    return (response, length) if return_len else response


def _attach_pm_kvq_logits_processor(model, gen_kwargs):
    state = getattr(model, "pm_kvq_progressive_state", None)
    processor = getattr(model, "pm_kvq_entropy_processor", None)
    if not state or not state.get("enabled", False) or processor is None:
        return

    reset_entropy_state(state)
    if getattr(model, "pm_kvq_entropy_forward_wrapped", False):
        return

    from transformers.generation.logits_process import LogitsProcessorList

    logits_processor = gen_kwargs.get("logits_processor")
    if logits_processor is None:
        logits_processor = LogitsProcessorList()
    elif not isinstance(logits_processor, LogitsProcessorList):
        logits_processor = LogitsProcessorList(list(logits_processor))

    if not any(item is processor for item in logits_processor):
        logits_processor.append(processor)

    gen_kwargs["logits_processor"] = logits_processor
