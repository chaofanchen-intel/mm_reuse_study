"""场景六 + 中途换指令的汇总（bench.instr_once --switch 的记录）。

每个会话：第 0 次回答（会话的第一次，冷）不计；其余分三类：
  steady  距上次换指令 ≥ 1 次的回答，以及第一次换指令之前的回答
  to_new  换上新指令后的第一次回答（指令 B 在本会话第一次出现；--nonce 下也没有别的会话的缓存）
  back    换回 A 后的第一次回答（A 在本会话前面用过，可能还在前缀缓存里）
首 token 取各类的中位数；正确率按当时生效的指令判（A 报颜色，B 报冷暖）。
另记“跟随”：答案的第一个词属于当时指令要的那类词（A：8 个颜色词；B：warm / cool / neutral），即换指令是否生效，
与模型判得对不对分开（BAGEL 会把紫色说成 warm，那是判错，不是没换上）。

python -m bench.switch_summary results/g6-v2-switch/5880/*/records.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

ORDER = {"short": 0, "long": 1, "xlong": 2}
COLORS = {"red", "green", "blue", "yellow", "purple", "orange", "white", "black"}
CLASSES = {"warm", "cool", "neutral"}


def followed(task: int, text: str) -> bool:
    w = [x.strip(".,!\"' \n") for x in (text or "").lower().split()]
    return bool(w) and w[0] in (COLORS if task == 0 else CLASSES)


def classify(r: dict, switch: list[int]) -> str | None:
    k, s = r["index"], r.get("since_switch")
    if k == 0:
        return None
    if s == 0:
        return "to_new" if k == switch[0] else "back"
    return "steady"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--json")
    a = p.parse_args()
    cells: dict = defaultdict(lambda: defaultdict(list))
    ok: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    foreign = set()
    for fn in a.files:
        for line in open(fn):
            rec = json.loads(line)
            if "_meta" in rec or not rec.get("switch"):
                continue
            if rec.get("gpu_foreign_procs"):
                foreign.add(rec["session"])
            key = (rec["variant"], rec["mode"], rec["instr"])
            for r in rec["requests"]:
                c = classify(r, rec["switch"])
                if c is None:
                    continue
                if r.get("error"):
                    ok[key]["errors"][1] += 1
                    continue
                if r.get("ttft_ms") is not None:
                    cells[key][c].append(r["ttft_ms"])
                ok[key][c][0] += bool(r["correct"])
                ok[key][c][1] += 1
                ok[key]["all"][0] += bool(r["correct"])
                ok[key]["all"][1] += 1
                if c != "steady":
                    ok[key]["sw_follow"][0] += followed(r["task"], r.get("text", ""))
                    ok[key]["sw_follow"][1] += 1
    out = []
    print("| 框架 | 接口 | 指令 | 稳态 | 换新指令后第 1 次 | 换回 A 后第 1 次 | 换后第 1 次跟随 | 换后第 1 次答对 | 全部答对 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key in sorted(cells, key=lambda k: (k[0], k[1], ORDER.get(k[2], 9))):
        med = {c: (round(statistics.median(v)) if v else None) for c, v in cells[key].items()}
        o = ok[key]
        sw = [o["to_new"][0] + o["back"][0], o["to_new"][1] + o["back"][1]]
        row = {"variant": key[0], "mode": key[1], "instr": key[2], "ttft": med,
               "n": {c: len(v) for c, v in cells[key].items()}, "correct": {c: list(v) for c, v in o.items()}}
        out.append(row)
        print(f"| {key[0]} | {key[1]} | {key[2]} | {med.get('steady')} | {med.get('to_new')} (n={len(cells[key]['to_new'])}) "
              f"| {med.get('back')} | {o['sw_follow'][0]}/{o['sw_follow'][1]} | {sw[0]}/{sw[1]} | {o['all'][0]}/{o['all'][1]}"
              f"{' 错误 ' + str(o['errors'][1]) if o['errors'][1] else ''} |")
    if foreign:
        print(f"\n有别人进程的会话：{sorted(foreign)}")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
