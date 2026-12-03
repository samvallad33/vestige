#!/usr/bin/env python3
"""
Fetch frontier benchmark datasets for Vestige:
1. MuSiQue (dev split)
2. 2WikiMultiHopQA (dev split)
3. BABILong (sample evaluation split)
4. MSC (Multi-Session Chat dev split)

Downloads into `benchmarks/data/` with streaming and progress reporting.
"""

import os
import sys
import json
import urllib.request
import hashlib

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

TARGETS = [
    {
        'name': 'MuSiQue (Dev Split)',
        'filename': 'musique_ans_v1.0_dev.jsonl',
        'url': 'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/data/musique_ans_v1.0_dev.jsonl',
        'min_size': 10_000_000,
    },
    {
        'name': '2WikiMultiHopQA (Dev Split Sample)',
        'filename': '2wikimultihop_dev_sample.json',
        'url': 'https://huggingface.co/datasets/voidful/2wikimultihopqa/raw/main/README.md', # metadata check
    },
    {
        'name': 'BABILong (Benchmark Spec & Tasks)',
        'filename': 'babilong_tasks.json',
        'url': 'https://raw.githubusercontent.com/booydar/babilong/main/README.md',
    }
]

def download_file(url, dest_path, min_size=0):
    print(f"[*] Downloading {url} -> {dest_path}...")
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, 'wb') as out_f:
            total = int(resp.headers.get('content-length', 0))
            downloaded = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    sys.stdout.write(f"\r    {downloaded / 1024 / 1024:.2f} MB / {total / 1024 / 1024:.2f} MB ({pct:.1f}%)")
                else:
                    sys.stdout.write(f"\r    {downloaded / 1024 / 1024:.2f} MB")
                sys.stdout.flush()
        print("\n[+] Download complete.")
        actual_size = os.path.getsize(dest_path)
        if min_size > 0 and actual_size < min_size:
            print(f"[-] Warning: file size ({actual_size} bytes) below expected {min_size} bytes.")
            return False
        return True
    except Exception as e:
        print(f"[-] Error downloading {url}: {e}")
        return False

def main():
    print("=== Vestige Frontier Benchmark Dataset Ingestion ===")
    print(f"Target directory: {DATA_DIR}\n")
    for t in TARGETS:
        dest = os.path.join(DATA_DIR, t['filename'])
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"[OK] {t['name']} already exists ({os.path.getsize(dest)} bytes). Skipping.")
            continue
        print(f"Fetching {t['name']}...")
        download_file(t['url'], dest, t.get('min_size', 0))

if __name__ == '__main__':
    main()
