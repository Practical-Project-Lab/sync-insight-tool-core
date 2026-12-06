"""masking secrets in stored text, shared by the episode and decision stores"""
import re

SECRET = [(re.compile(r'sk-[A-Za-z0-9_\-]{20,}'), '[MASKED_API_KEY]'),
          (re.compile(r'(?i)\b(api[_-]?key|secret|token|password|passwd|pwd)\b(\s*[:=]\s*)\S+'), r'\1\2[MASKED]'),
          (re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'), '[MASKED_GH_TOKEN]'), (re.compile(r'hf_[A-Za-z0-9]{30,}'), '[MASKED_HF_TOKEN]'),
          (re.compile(r'AKIA[0-9A-Z]{16}'), '[MASKED_AWS_KEY]'),
          (re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----'), '[MASKED_PRIVATE_KEY]')]

def mask(t):
    for p, r in SECRET: t = p.sub(r, t)
    return t

def mask_deep(x):
    """every string inside dicts / lists"""
    if isinstance(x, str): return mask(x)
    if isinstance(x, dict): return {k: mask_deep(v) for k, v in x.items()}
    if isinstance(x, list): return [mask_deep(v) for v in x]
    return x
