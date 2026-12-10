"""Strict oracle shared by synthetic native Wiki recall experiments."""


def matches(answer, first, second):
    if not isinstance(answer, str):
        return False
    text = answer.strip().removesuffix("<|im_end|>").strip()
    labels = [field.strip() for field in text.split(",")]
    return labels == [first, second]
