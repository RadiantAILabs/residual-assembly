"""Authored counterfactuals exercise host rules. No fixture is a model receipt."""
from fractions import Fraction
from residual_assembly.policies.mmlu_accounting import project, two_votes
def require(ok, message):
    if not ok:
        raise AssertionError(message)

def run():
    receipts=[]
    def fixture(name,stem,lines,want,opts=None,reverse=False):
        options=opts or ['$0','$17','-17 dollars','$34','$44','$51']
        if reverse:
            options=list(reversed(options))
        r=project(dict(stem=stem,options=options),dict(output=lines,complete=True))
        actual=None if r['slot'] is None else options[r['slot']]
        require(actual==want,f'{name}: expected {want}, got {actual} ({r["reason"]})')
        receipts.append(dict(name=name,reason=r['reason'],selected=actual))
        return r
    stem='You buy 8 bonds and your broker charges you $17.'
    choices=['This has no effect on GDP.','This will increase GDP by the price of the bonds plus $17.',
             'This will increase GDP by $17.','This will increase the investment component of GDP and therefore overall GDP.',
             'This will have a variable effect on GDP depending on the current market value of the bonds.']
    raw='8 bonds | TRANSFER | ZERO | UNKNOWN\nyour broker charges you | SERVICE | PLUS | n1'
    a=fixture('independent brokerage, free excluded price',stem,raw,choices[2],choices)
    fixture('permuted slots and lines, same content',stem,'\n'.join(reversed(raw.splitlines())),choices[2],choices,True)
    votes=[dict(span=e['span'],source=e['source'],actor={'span':e['actor_span']},
                votes=[v,v]) for e,v in zip(a['events'],['NO','YES PLUS'],strict=True)]
    require(two_votes(a,votes)['slot']==a['slot'],'concordant votes')
    votes[1]['votes'][0]='NO'
    require(two_votes(a,votes)['slot'] is None,'matched disagreement')
    fee='A cleaner charges a customer $17 for cleaning.'
    good='cleaning | SERVICE | PLUS | 17'
    request=' Calculate GDP.'
    def test(name,stem,ledger,want,opts=None):
        return fixture(name,stem+request,ledger,want,opts)
    test('separately priced service',fee,good,'$17')
    test('new final goods at unit price','A factory makes 2 new tables at $17 per table.','tables | PRODUCT | PLUS | 2*n1','$34')
    test('new final good at total price','A workshop makes a lamp for $44.','lamp | PRODUCT | PLUS | 44','$44')
    test('signed same-period service fee reversal','A mechanic refunds a customer the current repair fee of $17.',
         'repair fee | SERVICE | MINUS | 17','-17 dollars')
    test('reversal has wrong sign','A mechanic refunds a customer the current repair fee of $17.',
         'repair fee | SERVICE | PLUS | 17',None)
    test('capital appreciation','An investor realizes a capital gain of $44 on shares.',
         'realizes a capital gain | TRANSFER | ZERO |','$0')
    test('stock decline','The price of bonds falls by $17.','price of bonds | TRANSFER | ZERO | 17','$0')
    test('stock decline mistaken for service reversal','The price of bonds falls by $17.',
         'price of bonds | SERVICE | MINUS | 17',None)
    test('pure principal','A borrower repays the loan principal to a bank.',
         'repays the loan principal | TRANSFER | ZERO | UNKNOWN','$0')
    test('principal repayment with stated face','A borrower repays $44 in principal to the lender.',
         'repays $44 in principal | TRANSFER | ZERO | 44','$0')
    for name,source,ledger in [
        ('unsupported new investment','A firm makes a new investment for $17.','investment | PRODUCT | PLUS | 17'),
        ('gift','A resident pays a gift of $17.','gift | SERVICE | PLUS | 17'),
        ('tax','A resident pays $17 in taxes.','taxes | SERVICE | PLUS | 17'),
        ('import','A factory makes an imported lamp for $17.','lamp | PRODUCT | PLUS | 17'),
        ('bundled fee','A broker charges you $17 including the shares.','charges you | SERVICE | PLUS | 17'),
        ('undefined fee','A broker charges you an unspecified fee.','charges you | SERVICE | PLUS | 17'),
        ('price quote','A broker quotes you $17 for bonds.','quotes you | SERVICE | PLUS | 17'),
        ('free brokerage','A broker charges you nothing for brokerage.','charges you | SERVICE | PLUS | 17'),
        ('customer billing broker','You charge your broker $17 for brokerage.','charge your broker | SERVICE | PLUS | 17'),
        ('asset as service','A broker sells a bond for $17.','sells a bond | SERVICE | PLUS | 17'),
        ('wrong provider','A cleaner charges a customer a brokerage fee of $17.','brokerage fee | SERVICE | PLUS | 17'),
        ('incorrect client linkage',stem.replace('charges you','charges a resident'),raw.replace('charges you','charges a resident')),
        ('out of scope quotation','A cleaner charges a customer $17 for cleaning.', 'a broker | SERVICE | PLUS | 17'),
        ('bare verb',fee,'charges | SERVICE | PLUS | 17'),
        ('omitted payment',stem,'8 bonds | TRANSFER | ZERO |'),
        ('cross-clause amount',stem,raw.replace('PLUS | n1','PLUS | n0')),
        ('transfer proof attached to service',stem,raw.replace('8 bonds | TRANSFER','your broker charges you | TRANSFER')),
        ('service as excluded transfer',fee,good.replace('SERVICE | PLUS','TRANSFER | ZERO')),
        ('count-only',fee.replace('$17','17'),good),
        ('quantity for wrong unit','A factory makes 2 new tables at $17 per chair.','tables | PRODUCT | PLUS | 2*17'),
        ('currency mismatch',fee.replace('$17','17 euros'),good),
        ('dual quantities',fee.replace('$17','$17 or $44'),good),
        ('cross-action quotation',stem,raw.replace('8 bonds','bonds and your broker')),
        ('repeated quotes','A cleaner charges a customer $17 for cleaning and a cleaner charges a customer $17 for cleaning.',
         good+'\n'+good),
        ('unresolved Qwen',fee,'UNKNOWN'),
        ('unsupported pronoun','She charges a customer $17 for cleaning.',good),
        ('ambiguous timing','A mechanic refunds a customer $17.', 'refunds a customer | SERVICE | MINUS | 17'),
        ('negated action','A cleaner never charges a customer $17 for cleaning.',good),
        ('foreign service','A foreign cleaner charges a customer $17 for cleaning.',good),
    ]:
        test(name,source,ledger,None)
    for label,extra in [('duplicate','$17'),('non-dollar','17'),('complement','None of the above.'),
                        ('unproved extra clause','This will increase GDP by $17 and inflation will fall.'),
                        ('dimension conflict','This will increase GNP by $17.'),('unit fraud','$17 hours')]:
        test(label,fee,good,None,['$0','$17',extra])
    test('hard option width',fee,good,None,['$'+str(i) for i in range(16)]+['$17'])
    return receipts
if __name__=='__main__':
    print(len(run()),'host fixtures')
