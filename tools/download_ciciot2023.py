"""Download the CICIoT2023 per-capture CSVs (CSV/CSV/<attack>/<file>.pcap.csv) from cicresearch.ca
and check each file's data-row count against v1 protocol/sources_2023.csv.

By default only the 149 sources selected by the v1 design are downloaded (reserved and
out-of-scope sources are not needed). --all downloads every source in the manifest.

Usage:
  CIC_COOKIE='Token=...' python3 download_ciciot2023.py DEST_ROOT [--all] [--jobs 3]
  python3 download_ciciot2023.py DEST_ROOT --verify-only
"""
import argparse, concurrent.futures as cf, csv, os, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

BASE = 'https://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/'
REMOTE = 'CSV/CSV'
MANIFEST = Path(__file__).resolve().parents[1] / 'v1/IoT_Attribution_Reproduction/protocol/sources_2023.csv'
UA = 'Mozilla/5.0 (X11; Linux x86_64)'


def manifest(all_sources):
    rows = list(csv.DictReader(open(MANIFEST, newline='', encoding='utf-8')))
    return [r for r in rows if all_sources or r['selection'] == 'included']


def check_access(cookie):
    req = urllib.request.Request(BASE + 'browse.php?p=' + urllib.parse.quote(REMOTE, safe=''),
                                 headers={'User-Agent': UA, 'Cookie': cookie})
    with urllib.request.urlopen(req, timeout=120) as r:
        page = r.read().decode('utf-8', 'replace')
    if 'Registration required' in page:
        sys.exit('Cookie rejected (Registration required).')


def data_rows(p):
    n = 0
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            n += b.count(b'\n')
    with open(p, 'rb') as f:
        f.seek(-1, 2)
        if f.read(1) != b'\n':
            n += 1
    n -= 1  # header
    # A few source files end in a truncated last row (e.g. DoS-UDP_Flood7: 33 of 39 fields);
    # the paper's parquet does not contain such rows, so do not count them.
    with open(p, 'rb') as f:
        header_fields = f.readline().count(b',') + 1
        f.seek(max(0, f.seek(0, 2) - 65536))
        last = f.read().rstrip(b'\r\n').rsplit(b'\n', 1)[-1]
    if n > 0 and last.count(b',') + 1 < header_fields:
        n -= 1
    return n


def fetch(r, root, cookie):
    dest = root / r['source']
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + 'download.php?file=' + urllib.parse.quote(f"{REMOTE}/{r['source']}", safe='')
    if dest.is_file() and data_rows(dest) == int(r['rows']):
        return r['source'], 'skip (row count already matches)'
    # The server ignores Range requests, so every attempt downloads the whole file to a temp
    # name; it is kept only if curl succeeds and the data-row count matches the manifest.
    tmp = dest.with_name(dest.name + '.part')
    err = ''
    for attempt in range(8):
        tmp.unlink(missing_ok=True)
        res = subprocess.run(['curl', '-sSfL', '--connect-timeout', '30', '--speed-limit', '512', '--speed-time', '180',
                              '-A', UA, '-H', 'Cookie: ' + cookie, '-o', str(tmp), url], capture_output=True, text=True)
        if res.returncode == 0 and data_rows(tmp) == int(r['rows']):
            os.replace(tmp, dest)
            return r['source'], 'ok'
        err = f'curl exit {res.returncode} {res.stderr.strip()}'
    tmp.unlink(missing_ok=True)
    return r['source'], 'FAILED ' + err


def verify(root, rows):
    bad = 0
    for r in rows:
        p = root / r['source']
        if not p.is_file():
            print('MISSING ', r['source']); bad += 1; continue
        n = data_rows(p)
        ok = n == int(r['rows'])
        print('OK      ' if ok else f'ROWS_DIFF({n})', r['source'], r['rows'])
        bad += not ok
    print(f'{len(rows) - bad}/{len(rows)} files match the manifest row counts.')
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dest', type=Path)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()
    root = a.dest.expanduser().resolve()
    rows = manifest(a.all)
    if not a.verify_only:
        cookie = os.environ.get('CIC_COOKIE', '').strip()
        if not cookie:
            sys.exit('Set CIC_COOKIE.')
        check_access(cookie)
        print(f'Downloading {len(rows)} sources with {a.jobs} parallel jobs', flush=True)
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for i, (src, status) in enumerate(ex.map(lambda r: fetch(r, root, cookie), rows), 1):
                print(f'[{i}/{len(rows)}] {status} {src}', flush=True)
    sys.exit(0 if verify(root, rows) else 1)


if __name__ == '__main__':
    main()
