import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, prompt, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)

ids = tokenizer.encode(prompt, add_special_tokens=False)
print("ids:", ids)
with torch.no_grad():
    logits = model(torch.tensor([ids])).logits[0, -1]
logits.numpy().astype(np.float32).tofile(out_path)
print("top token:", repr(tokenizer.decode([int(logits.argmax())])))
