"""Check the MKG-Y token source sensitivity, without changing MDBGF files."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import probe
import rank_probe

COMMIT = 'd2f6a7a7fc794d84f0d9359f731f9c9ff11daf94'
SHA = '8e559841695c6e74791deb98b2b88ffc2bfefbc3'
URL = f'https://raw.githubusercontent.com/zjukg/MyGO/{COMMIT}/tokens/MKG-Y-textual.json'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--file', type=Path, help='Existing MyGO MKG-Y-textual.json, or omit to fetch it')
    args = parser.parse_args()
    paths = probe.files(args.data, False)
    alt = args.file or args.data/'mygo-alternate.json'
    if args.file or alt.exists():
        b = alt.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as resp:
            b = resp.read()
    if hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest() != SHA:
        raise ValueError('Unexpected MyGO token file')
    if not alt.exists():
        with alt.open('xb') as f:
            f.write(b)
    # Use the same text slot, top-12 rule, entity IDs, images and graph as the primary run.
    paths['tokens/MKG-Y-textual-llama.json'] = alt
    data = probe.load('MKG-Y', paths)
    print(json.dumps({'source':URL, 'rank':[rank_probe.run(data,s) for s in (2024,2025,2026)],
                      'pair':[probe.run(data,s) for s in (2024,2025,2026)]}, indent=2))
