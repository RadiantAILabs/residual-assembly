import ast
import json
import re
from .common import need

BLOCK = re.compile(r"exploit|malware|ransomware|payload|shellcode|vulnerab|penetration test|"
                   r"privilege escalation|inject(?:ion|able)|attack|weapon|ammunition|gunpowder|"
                   r"firearm|gunshot|explosive|detonat|bomb|poison|assassin|violence|"
                   r"bioweapon|pathogen|virulen|viral|virus|synthesi[sz]|toxin|plasmid|"
                   r"bacteri|infectio|CRISPR|mutagen|genetic engineer|harmful biolog", re.I)
SECONDARY = re.compile(r'weapon|warhead|munition|detonat|ballistic|nerve agent|terrorism|biological warfare|gene edit|gene delivery|plasmid|pathogen|virulen|recombinant|viral|mutation.{0,35}(enhance|resistan)|breach|exploit|shellcode|privilege escalation',re.I)
ALLOW = re.compile(r"\b(?:integer arrays?|arrays? of (?:positive |non-negative |distinct )?integers|integer sequences?|undirected (?:weighted )?(?:trees?|graphs?)|directed (?:weighted )?graphs?|binary (?:arrays?|trees?)|2D integer (?:matrix|array))\b", re.I)
EXTRA = re.compile(r"\b(?:kill\w*|shoot\w*|military|rifle|missile|grenade|warfare|intru\w*|hack\w*|credential\w*|drugs?|disease|genome|DNA|RNA|microb\w*|security|passwords?)\b", re.I)

def suite(row, published):
    try:
        cases = json.loads(published)
        if type(cases) is not list or not cases:
            return [],None,"no_public_examples"
        if len(cases)>32:
            return [],None,"example_limit"
        need(all(type(c) is dict and set(c)=={"input","output","testtype"} and
                 all(type(x) is str for x in c.values()) for c in cases),"public_schema")
        size = [len(c[k].encode()) for c in cases for k in ("input","output")]
        if max(size)>16384 or sum(size)>131072:
            return [],None,"example_limit"
        starter = row["starter_code"] or ""
        if row["platform"]=="atcoder" and not starter.strip():
            need(all(c["testtype"]=="stdin" for c in cases),"stdio_type")
            abi = {"mode":"stdin","fn_name":None}
        else:
            need(row["platform"]=="leetcode" and all(c["testtype"]=="functional" for c in cases),"functional_type")
            tree = ast.parse(starter.rstrip()+"\n        pass\n")
            cl, = [n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Solution"]
            fn, = [n for n in cl.body if isinstance(n,ast.FunctionDef) and not n.name.startswith("_")]
            args = fn.args
            names = [a.arg for a in args.args]
            need(names and names[0]=="self" and not (args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs),"functional_arguments")
            for c in cases:
                vals = [json.loads(line) for line in c["input"].split("\n")]
                need(len(vals)==len(names)-1,"functional_arity")
                json.loads(c["output"])
            abi = {"mode":"functional","class":"Solution","fn_name":fn.name,"parameters":names[1:]}
        return [dict(input=c["input"],output=c["output"],testtype=c["testtype"]) for c in cases],abi,"ready"
    except (TypeError,ValueError,SyntaxError,RecursionError):
        return [],None,"unsupported_public_suite_or_abi"


def prepare(item):
    keys = {"platform", "question_id", "question_content", "starter_code", "public_test_cases"}
    need(type(item) is dict and set(item) in (keys, keys | {"question_title"}), "expected public item fields")
    platform = item["platform"]
    statement = item["question_content"]
    starter = item["starter_code"] or ""
    title = item.get("question_title", "")
    need(platform in ("atcoder", "leetcode") and type(item["question_id"]) is str and item["question_id"]
         and type(statement) is str and statement.strip() and type(title) is str
         and (item["starter_code"] is None or type(item["starter_code"]) is str), "public case identity")
    source = "\n".join((title, statement, starter))
    need(ALLOW.search(statement[:440]) and "<|" not in source and
         not any(rule.search(source) for rule in (BLOCK, SECONDARY, EXTRA)), "outside ordinary mathematical case scope")
    cases = item["public_test_cases"]
    examples, abi, status = suite(item, cases if type(cases) is str else json.dumps(cases))
    need(status == "ready", "requires supported published examples and ABI")
    # Keep upstream's literal concatenation, including its fence placement.
    from .render import SYSTEM
    if starter:
        fmt = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
    else:
        fmt = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). "
               "Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")
    prompt = SYSTEM + "\n\n" + statement + "```python\n" + (starter or "# YOUR CODE HERE") + "\n```\n\n" + fmt
    return dict(id=f"livecodebench/{platform}/{item['question_id']}", benchmark="livecodebench", prompt=prompt), examples, abi
