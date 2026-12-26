"""Download CICIoMT2024 WiFI_and_MQTT/attacks/CSV (train + test) from cicresearch.ca
using the browser session cookie, then verify every file against protocol/sources_2024.csv.

Usage:
  CIC_COOKIE='Token=...' python3 download_ciciomt2024.py DEST_ROOT
  python3 download_ciciomt2024.py DEST_ROOT --verify-only

DEST_ROOT becomes the value of "ciciomt2024_root" in paths.json.
"""
import argparse, csv, hashlib, html.parser, os, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

BASE = 'https://cicresearch.ca/IOTDataset/CICIoMT2024/'
FOLDER = 'WiFI_and_MQTT/attacks/CSV'
MANIFEST = Path(__file__).resolve().parents[1] / 'v1/IoT_Attribution_Reproduction/protocol/sources_2024.csv'
UA = 'Mozilla/5.0 (X11; Linux x86_64)'


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.hrefs = []
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            h = dict(attrs).get('href')
            if h: self.hrefs.append(h)


def get(url, cookie):
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Cookie': cookie})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode('utf-8', 'replace')


def file_links(split, cookie):
    url = BASE + 'browse.php?p=' + urllib.parse.quote(f'{FOLDER}/{split}', safe='')
    page = get(url, cookie)
    if 'Registration required' in page:
        sys.exit('Cookie rejected (Registration required). Copy a fresh cookie from the browser.')
    p = Links(); p.feed(page)
    out = {}
    for h in p.hrefs:
        full = urllib.parse.urljoin(url, h)
        dec = urllib.parse.unquote(full)
        if '.csv' not in dec.lower():
            continue
        name = dec.rstrip('/').split('/')[-1].split('=')[-1]
        name = name.split('/')[-1]
        if name.lower().endswith('.csv'):
            out[name] = full
    if not out:
        Path(f'listing_{split}.html').write_text(page, encoding='utf-8')
        sys.exit(f'No CSV links found for {split}; page saved to listing_{split}.html for inspection.')
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def verify(root):
    rows = list(csv.DictReader(open(MANIFEST, newline='', encoding='utf-8')))
    bad = 0
    for r in rows:
        p = root / r['file_id']
        if not p.is_file():
            print('MISSING ', r['file_id']); bad += 1; continue
        ok = sha256(p) == r['container_sha256']
        print('OK      ' if ok else 'SHA_DIFF', r['file_id'], f"({r['selection']})")
        bad += not ok
    expected = {r['file_id'] for r in rows}
    for p in sorted((root / FOLDER).rglob('*')):
        if p.is_file() and p.relative_to(root).as_posix() not in expected:
            print('EXTRA   ', p.relative_to(root).as_posix())
    print(f'{len(rows) - bad}/{len(rows)} files match the paper manifest.')
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dest', type=Path)
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()
    root = a.dest.expanduser().resolve()
    if not a.verify_only:
        cookie = os.environ.get('CIC_COOKIE', '').strip()
        if not cookie:
            sys.exit('Set CIC_COOKIE to the Cookie header copied from the browser.')
        # Download URLs are built from the manifest (browse.php listing is slow/unreliable).
        for r in csv.DictReader(open(MANIFEST, newline='', encoding='utf-8')):
            if True:
                p = root / r['file_id']; p.parent.mkdir(parents=True, exist_ok=True)
                url = BASE + 'download.php?file=' + urllib.parse.quote(r['file_id'], safe='')
                if p.is_file() and r['container_sha256'] == sha256(p):
                    print('SKIP', r['file_id'], '(hash already matches)', flush=True); continue
                name = r['file_id']
                print('GET', name, flush=True)
                # Server ignores Range: download whole file to .part, keep only if SHA-256 matches.
                tmp = p.with_name(p.name + '.part')
                for attempt in range(8):
                    tmp.unlink(missing_ok=True)
                    res = subprocess.run(['curl', '-sSfL', '--connect-timeout', '30', '--speed-limit', '512', '--speed-time', '180',
                                          '-A', UA, '-H', 'Cookie: ' + cookie, '-o', str(tmp), url])
                    if res.returncode == 0 and sha256(tmp) == r['container_sha256']:
                        os.replace(tmp, p); break
                    print(f'  retry {attempt + 1} (curl exit {res.returncode})', flush=True)
                else:
                    tmp.unlink(missing_ok=True)
                    print('FAILED', name, flush=True)
    sys.exit(0 if verify(root) else 1)


if __name__ == '__main__':
    main()
