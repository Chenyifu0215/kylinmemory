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
    _scene = re.compile(r"回顾|复盘|规划|路线图|整体背景|总体计划|\b(?:recap|retrospective|roadmap|overview|plan for)\b")

    @classmethod
    def route(cls, query: str) -> str:
        text = query.casefold().strip().strip(".,!?。！？、， ")
        if not text or cls._ack.fullmatch(text) or cls._format.fullmatch(text):
            return "skip"
        return "scene" if cls._scene.search(text) else "fact"
