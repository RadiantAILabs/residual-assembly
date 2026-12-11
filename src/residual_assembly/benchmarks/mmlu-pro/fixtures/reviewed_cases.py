"""Exercise both public CLIs and their installed policy with fixed synthetic emissions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from producers import receipts
import predict
from residual_assembly.policies.mmlu_surface import validate_case
from residual_assembly.runtime.policy import execute

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'fixtures' / 'reviewed'


def run(plan):
    pins = receipts.load(FIX / 'pins.json')
    results = {}
    with TemporaryDirectory() as work:
        def cli(*args):
            result = subprocess.run([sys.executable, '-B', *args], text=True, capture_output=True, cwd=work)
            if result.returncode:
                raise ValueError(result.stderr)
            return result.stdout.strip()

        for name, guard in [('bakery', 'admitted'), ('bakery-gdp', 'grounded')]:
            def file(kind):
                return FIX / f'{name}-{kind}.json'

            def pin(kind):
                return pins[file(kind).name]

            args = ['--case', file('case'), '--case-sha256', pin('case'), '--check']
            cli(ROOT / 'predict.py', *args)
            cli(ROOT / 'produce.py', *args)
            args = ['--public', file('public'), '--public-sha256', pin('public'),
                    '--native', file('native'), '--native-sha256', pin('native')]
            if guard == 'grounded':
                args += ['--ledger', file('ledger'), '--ledger-sha256', pin('ledger')]
            cli(ROOT / 'prepare.py', *args, '--check')
            output = Path(work) / (name + '.json')
            cli(ROOT / 'prepare.py', *args, '-o', output)
            row = receipts.load(output, pin('row'))
            if row != receipts.load(file('row'), pin('row')):
                raise ValueError('raw case/receipt projection differs')
            cmd = [sys.executable, '-B', '-m', 'residual_assembly.runtime.qexec', str(ROOT / 'policy.tqc'),
                   '--prompt-file', str(output)]
            result = json.loads(subprocess.check_output(cmd, cwd=work, text=True))
            if result['value'] != 'C' or result['trace'][-1] != dict(taken=True, **{'return':'prior', 'unless':guard}):
                raise ValueError('wrong public fixture fallback')
            results[name] = dict(value=result['value'], returned_at=guard, screen=row['row']['screen'])

        # Exercise the normal generation orchestration. Substitute only the local
        # checkpoint read and native draw. The no-correction path needs no model.
        case_path = FIX / 'bakery-case.json'
        native = receipts.load(FIX / 'bakery-native.json', pins['bakery-native.json'])
        out = Path(work) / 'capture'
        argv = ['predict.py', '--case', str(case_path), '--model', 'fixture-checkpoint',
                '--seed', '17', '--out', str(out)]
        stdout = io.StringIO()
        with patch.object(sys, 'argv', argv), patch.object(receipts, 'check_model'), \
                patch('producers.native_sample.sample', return_value=native) as draw, redirect_stdout(stdout):
            predict.main()
        draw.assert_called_once_with(Path('fixture-checkpoint'), receipts.load(FIX/'bakery-public.json'), 17)
        if stdout.getvalue().strip() != 'C' or receipts.load(out/'row.json') != receipts.load(FIX/'bakery-row.json'):
            raise ValueError('new-case orchestration did not carry native evidence')

    case = receipts.load(FIX/'bakery-case.json')
    public = predict.reviewed_public(case)
    for stem in [None, ' ', 'a' * 4097, 'price\x00', 'price <|im_start|>', 'price\nA) ambiguous']:
        try:
            predict.reviewed_public(dict(case,stem=stem))
        except ValueError:
            continue
        raise ValueError('invalid public stem accepted')
    for options in [None, ['one'], ['a'] * 11, ['a', 4], ['a', 'b' * 1025]]:
        try:
            validate_case(dict(case,options=options))
        except ValueError:
            continue
        raise ValueError('invalid option bounds accepted')
    for invalid in [dict(public,prompt='unreviewed header\n\n'+public['prompt']),
                    dict(public,benchmark='different')]:
        try:
            receipts.public_case(invalid)
        except ValueError:
            continue
        raise ValueError('invalid public record accepted')
    other = predict.reviewed_public(dict(case,stem=case['stem'].replace('Mina','Noëlle')))
    try:
        receipts.prepare_pinned(other,native,pins['bakery-native.json'],None,None)
    except ValueError:
        pass
    else:
        raise ValueError('mixed public and native receipts accepted')
    try:
        receipts.load(FIX/'bakery-case.json', pins['bakery-gdp-case.json'])
    except ValueError:
        pass
    else:
        raise ValueError('mismatched public source pin accepted')
    # A benign collision with the inherited source exclusion closes the
    # accounting route. A changed native emission must change the fallback.
    closed = dict(case,stem='The price trajectory (seasonally adjusted) rose from $10 to $12. Calculate GDP.')
    from residual_assembly.policies.mmlu_surface import accounting_source_allowed
    if accounting_source_allowed(closed):
        raise ValueError('inherited accounting exclusion missing')
    for letter in ['A','B']:
        # Change a decoded synthetic emission before native extraction.
        final = f'Answer: {letter}'
        emission = dict(model_manifest=predict.p.MODEL, prediction=final,
                        raw_generation=f'</think>\n{final}<|im_end|>', answer_channel='final')
        row = predict.p.prepare(closed,emission,accounting_source_allowed(closed))
        if row['screen'] is not None or execute(plan,{'row':row})['value'] != letter:
            raise ValueError('closed accounting source lost native fallback')
    return results
