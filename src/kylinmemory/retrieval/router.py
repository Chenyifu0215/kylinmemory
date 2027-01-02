"""Conservative, local routing for request-time memory retrieval."""

import re


class QueryRouter:
    _ack = re.compile(
        r"(?:你好|您好|嗨|早上好|晚上好|好的?|可以|收到|明白了?|谢谢(?:你)?|多谢|继续|"
        r"hi|hello|hey|good morning|good evening|ok(?:ay)?|thanks|thank you|got it|continue)"
    )
    _format = re.compile(
        r"(?:请)?(?:格式化代码|代码格式化|翻译(?:成|为)(?:中文|英文)|"
        r"format (?:the )?code|translate (?:to|into) (?:chinese|english))"
    )

    @classmethod
    def should_skip(cls, query: str) -> bool:
        text = query.casefold().strip().strip(".,!?。！？、， ")
        return not text or bool(cls._ack.fullmatch(text) or cls._format.fullmatch(text))
