#!/usr/bin/env bash
# shoot.sh <from-id> <to-id> <name>：截取报告一段，按 1700 px 切页
python3 cut.py "$1" "$2" "$3.html" && timeout 150 firefox --headless --profile "$PWD/prof" --window-size 1300,12000 --screenshot "$PWD/$3.png" "file://$PWD/$3.html" >/dev/null 2>&1
python3 - "$3" <<'PY'
import sys
from PIL import Image
n=sys.argv[1]; im=Image.open(f"{n}.png"); g=im.convert("L"); w,h=g.size; px=g.load(); last=0
for y in range(h-1,0,-5):
    if any(px[x,y]<180 for x in range(0,w,7)): last=y; break
k=0
for y0 in range(0,last+20,1700):
    im.crop((0,y0,w,min(y0+1700,last+20))).save(f"{n}_{k}.png"); k+=1
print(n, k, "pages")
PY
