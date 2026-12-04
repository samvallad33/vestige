#!/usr/bin/env python3
"""Fetch real pre-mixed test cases from Hugging Face (`Salesforce/ConvoMem`)."""
import json
import os
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ConvoMem_HF')
os.makedirs(DATA_DIR, exist_ok=True)


def hf_tree(subpath):
    url = f'https://huggingface.co/api/datasets/Salesforce/ConvoMem/tree/main/{subpath}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def download_file(repo_path, dest_path):
    url = f'https://huggingface.co/datasets/Salesforce/ConvoMem/resolve/main/{repo_path}'
    print(f"[*] Downloading {repo_path}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest_path, 'wb') as out:
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            out.write(chunk)
    print(f"[+] Saved {dest_path} ({os.path.getsize(dest_path)} bytes)")


def main():
    base = 'core_benchmark/pre_mixed_testcases'
    cats = hf_tree(base)
    for c in cats:
        if c['type'] != 'directory':
            continue
        cat_name = os.path.basename(c['path'])
        sub = hf_tree(c['path'])
        # Drill down one more level if needed (e.g. evidence count or batched json)
        json_files = [x for x in sub if x['type'] == 'file' and x['path'].endswith('.json')]
        if not json_files:
            for d in sub:
                if d['type'] == 'directory':
                    sub2 = hf_tree(d['path'])
                    json_files.extend([x for x in sub2 if x['type'] == 'file' and x['path'].endswith('.json')])
                    if json_files:
                        break
        if json_files:
            target = json_files[0]
            dest = os.path.join(DATA_DIR, f"{cat_name}.json")
            if not os.path.exists(dest) or os.path.getsize(dest) < 1000:
                download_file(target['path'], dest)
            else:
                print(f"[OK] {dest} already exists")


if __name__ == '__main__':
    main()
