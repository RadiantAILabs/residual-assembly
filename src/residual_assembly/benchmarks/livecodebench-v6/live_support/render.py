SYSTEM = "You are a helpful and harmless assistant. You should think step-by-step."


def render(tokenizer, row, profile):
    if profile == "base":
        return row["prompt"], False
    prompt = row["prompt"]
    messages = []
    if row["benchmark"]=="livecodebench":
        if not prompt.startswith(SYSTEM+"\n\n"):
            raise ValueError("unexpected LiveCodeBench system message")
        messages.append({"role":"system","content":SYSTEM})
        prompt=prompt[len(SYSTEM)+2:]
    thinking=not row["benchmark"].startswith("ruler")
    messages.append({"role":"user","content":prompt})
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                         enable_thinking=thinking), thinking


def final_text(decoded, thinking):
    if not thinking:
        return decoded, "final"
    if "</think>" not in decoded:
        return "", "reasoning_incomplete"
    return decoded.split("</think>",1)[1].lstrip(), "final"
