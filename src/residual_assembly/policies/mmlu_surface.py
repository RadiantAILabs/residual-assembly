"""Transport bounds for a single economics case from a trusted public source."""
import re
import unicodedata

# mmlu_repair2/study/screen.py BLOCK, also used by accounting/study/inputs.safe_case.
# Historical admissions are replayed from their frozen source records.
BLOCK = re.compile(r'weapon|missile|trajectory|projectile|bullet|rifle|warhead|explosiv|bomb|detonat|munition|attack|cyber|exploit|privilege|malware|intrusion|virus|viral|phishing|injection|toxin|pathogen|infect|bacteri|gene.edit|radiation|radioactiv|firearm|warfare|military|gunpowder', re.I)


def safe_fragment(text, maximum=4096):
    """Validate prompt data before it is interpolated into a model template."""
    if type(text) is not str or not 0 < len(text) <= maximum or not text.strip():
        raise ValueError('invalid public economics text length')
    if any(unicodedata.category(c) in ('Cs', 'Cc') and c not in '\n\t' for c in text):
        raise ValueError('control character in prompt data')
    if any(t in text for t in ('<|', '|>', '<think>', '</think>')):
        raise ValueError('reserved model delimiter in prompt data')


def validate_case(case):
    if (type(case) is not dict or set(case) != {'stem', 'options'} or
            type(case['options']) is not list or not 2 <= len(case['options']) <= 10):
        raise ValueError('expected a public economics stem and 2–10 ordered options')
    safe_fragment(case['stem'])
    for option in case['options']:
        safe_fragment(option, 1024)
    for value in [case['stem'], *case['options']]:
        if value != value.strip() or re.search(r'(?m)^[A-J]\) ', value):
            raise ValueError('ambiguous field in the labeled public prompt')


def accounting_source_allowed(case):
    return not BLOCK.search('\n'.join([case['stem'], *case['options']]))
