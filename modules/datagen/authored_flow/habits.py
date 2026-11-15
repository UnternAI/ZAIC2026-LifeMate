import re

from datetime import datetime, timedelta


COMPOSED = FREE_TEXT - PLACE - {"expression"}


ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:?\d{2}|Z)?)?$")


def words(s) -> int:
    return len(str(s).split())
