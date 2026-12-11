#!/usr/bin/env python3
"""Project independently pinned public economics receipts to the sole policy input."""
import argparse
from pathlib import Path

from producers.receipts import load, prepare_pinned, save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,required=True)
    parser.add_argument('--public-sha256',help='detached digest of the reviewed public record file')
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--native-sha256',required=True)
    for name in ('bound','ledger'):
        parser.add_argument('--'+name,type=Path)
        parser.add_argument('--'+name+'-sha256')
    target=parser.add_mutually_exclusive_group(required=True)
    target.add_argument('-o','--output',type=Path)
    target.add_argument('--check',action='store_true',help='validate the complete stage bundle without writing')
    args=parser.parse_args()
    optional=[]
    for path,pin in [(args.bound,args.bound_sha256),(args.ledger,args.ledger_sha256)]:
        if (path is None)!=(pin is None):
            parser.error('each optional stage file requires its trusted SHA-256')
        optional.append(load(path,pin) if path is not None else None)
    public=load(args.public,args.public_sha256,limit=256 * 1024)
    row=prepare_pinned(public,load(args.native,args.native_sha256),args.native_sha256,*optional)
    if args.check:
        print('Validated public economics stage bundle')
    else:
        print(save(args.output,row))


if __name__=='__main__':
    main()
