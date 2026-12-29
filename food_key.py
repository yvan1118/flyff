"""将补给输入严格限定到游戏中已有的三行数字快捷栏。"""

import re
from unicodedata import normalize


def food_key(value):
    """只允许单个栏位，同时兼容中文输入法产生的全角字符。"""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:(ctrl|alt) *[+] *)?([0-9])", normalize("NFKC", value).strip().lower())
    if not match:
        return None
    modifier, number = match.groups()
    return f"{modifier.title()}+{number}" if modifier else number
