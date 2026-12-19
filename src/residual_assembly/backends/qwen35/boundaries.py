"""Per-row generation boundaries for a JSON object or a tagged calculation."""
import json

import torch
from transformers import StoppingCriteria


def complete(task, text):
    """Inspect only the generated suffix. Never use a reference answer."""
    if task == "json":
        if not text.rstrip().endswith("}"):
            return False
        try:
            return isinstance(json.loads(text), dict)
        except ValueError:
            return False
    if task != "math":
        raise ValueError(task)
    # A number can always acquire another digit. Require the line terminator.
    lines = text.split("\n")
    return (len(lines) >= 5 and not any(line.strip() for line in lines[4:])
            and all(line.startswith(tag) and line[len(tag):].strip()
                    for line, tag in zip(lines, ("[STEP 1]", "[STEP 2]", "[CHECK]", "[RESULT]"))))


class AnswerComplete(StoppingCriteria):
    def __init__(self, tokenizer, task, prompt_width):
        self.tokenizer = tokenizer
        self.task = task
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_width:],
                                            skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)
        return torch.tensor([complete(self.task, text) for text in texts],
                            device=input_ids.device, dtype=torch.bool)
