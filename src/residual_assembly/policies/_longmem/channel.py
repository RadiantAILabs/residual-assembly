"""Native post-trained Qwen channel boundary from profiles.py."""
def final_text(decoded, thinking):
    if not thinking:
        return decoded, "final"
    if "</think>" not in decoded:
        return "", "reasoning_incomplete"
    return decoded.split("</think>",1)[1].lstrip(), "final"
