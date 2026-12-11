"""Recognize a request for one historical scalar and an answer with a unit."""
import re

conversation = re.compile(r"\b(?:previous|earlier|prior|last|original)\s+(?:chat|conversation|discussion|session|message|exchange)s?\b", re.I)
version = re.compile(r"\b(?:previous(?:ly)?|original(?:ly)?|former(?:ly)?|initial(?:ly)?|used to|pre[- ]approved|before)\b", re.I)
measurement = re.compile(r"\b(?:amount|time|price|cost|rate|balance|budget|limit|weight|height|length|distance|speed|temperature|score|age|salary|how much|how fast|how tall|how heavy)\b", re.I)
number = r"\d+(?:,\d{3})*(?:\.\d+)?"
unit = r"(?:%|percent|dollars?|euros?|pounds?|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|miles?|kilomet(?:er|re)s?|meters?|metres?|kilograms?|kg|lbs?|mph|km/h|degrees?|points?)"
quantity = rf"{number}\s*{unit}"
value = re.compile(rf"(?:[$£€]\s*{number}|{quantity}(?:(?:\s+and\s+|,?\s+){quantity})*|{number}:\d{{2}}(?::\d{{2}})?(?:\s*(?:am|pm|a\.m\.|p\.m\.))?)", re.I)

def eligible(question):
    material = conversation.sub("", question)
    return bool(version.search(material) and measurement.search(material))

def scalar_value(text):
    return value.fullmatch(text.strip().rstrip(".")) is not None
