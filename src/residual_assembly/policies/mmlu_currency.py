import re

CURRENCY = re.compile(
    r'\b(?:dollars?|euros?|pounds? sterling|yen)\b|[£€]\s*\d|'
    r'\$\s*(?>\d+(?:,\d{3})*(?:\.\d+)?)(?![\w$]|\s*\$)', re.I
)
