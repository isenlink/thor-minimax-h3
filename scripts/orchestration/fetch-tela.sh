#!/bin/bash
# tela v0.5.1 逐文件抓取（raw.githubusercontent CDN，避开 git 协议断流）
cd <build-host>/tela-thor-u-20261207 || exit 1
[ -s tree.json ] || curl -sL --max-time 60 "https://api.github.com/repos/sfumato-ai/tela/git/trees/v0.5.1?recursive=1" -o tree.json
python3 -c "
import json
d = json.load(open('tree.json'))
blobs = [t['path'] for t in d['tree'] if t['type'] == 'blob']
open('filelist.txt', 'w').write('\n'.join(blobs))
print('files:', len(blobs), '| truncated:', d.get('truncated'))
"
mkdir -p tela-src-v051
rm -f fetch-fail.log
xargs -a filelist.txt -P 6 -I @FILE@ bash -c '
  p="@FILE@"
  out="tela-src-v051/$p"
  [ -s "$out" ] && exit 0
  mkdir -p "$(dirname "$out")"
  for t in 1 2 3 4 5 6; do
    curl -sL --max-time 90 -o "$out" "https://raw.githubusercontent.com/sfumato-ai/tela/v0.5.1/$p" && [ -s "$out" ] && exit 0
    sleep 3
  done
  echo "FAIL $p" >> fetch-fail.log
'
echo "FETCH-DONE files=$(find tela-src-v051 -type f 2>/dev/null | wc -l) fails=$(wc -l < fetch-fail.log 2>/dev/null || echo 0)"