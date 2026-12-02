"""v2 补丁（只为场景六：指令只发一次、之后只推帧）：从 external/mstar 当前工作树里挑出场景六用到的改动，导出成按顺序叠加的补丁。

v1 的研究改动是一叠（M0 → M1 → M3 → M3b → M4 → C1 → C2 → C4 → diag → G → C6 → C7），彼此有依赖；本脚本借用 v1 拆分脚本
（scripts/patches/split_mstar_series.py）的逐项剥离，取其中的一段前缀 M0..--upto，再加：
  C7  常驻指令视频会话（Rust 前端 /v1/video/stream），只动 main.rs 与新文件 video_session.rs，与其他项无关；
  K1  RTX 5880 的 moe_gemm 表（configs/kernel_tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json）放进包内
      mstar/kernels/tables/moe_gemm/，与上游 H100 / H200 / B300 / GB200 的表同一位置；不再需要 MSTAR_KERNEL_TABLES。
不含 C4 / C6（客户端发引用 / 预热组，属于整包重发的场景）、diag、G（BAGEL XPU）。

python scripts/patches/v2/make_mstar_v2.py [--upto M0|M1|M4|C2] [--out patches/v2/mstar-series-<tag>]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "patches"))
import split_mstar_series as s  # noqa: E402

TABLE_SRC = ROOT / "configs/kernel_tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json"
TABLE_DST = "mstar/kernels/tables/moe_gemm/NVIDIA_RTX_5880_Ada_Generation.json"
TITLES = dict((code, title) for _, code, title in s.STAGES)
TITLES["K1"] = "RTX 5880 Ada 的 Triton fused MoE 分块表（moe_gemm），Qwen3-Omni Thinker 形状（E=128, N=768, K=2048, top-8）"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upto", default="M0", help="v1 叠中取到哪一项（含）：M0 / M1 / M3 / M3b / M4 / C1 / C2")
    p.add_argument("--out")
    a = p.parse_args()
    order = [code for _, code, _ in s.STAGES]
    upto = order.index(a.upto)
    if upto > order.index("C2"):
        raise SystemExit("v2 只取到 C2（C4 之后是整包重发场景的改动）")
    release = s.git("describe", "--tags", "--exact-match", "HEAD", check=False).strip() or s.git("rev-parse", "--short", "HEAD").strip()
    out = Path(a.out) if a.out else ROOT / "patches" / "v2" / f"mstar-series-{release}"

    files = {f: (s.REPO / f).read_text() if (s.REPO / f).exists() else None for f in s.FILES}
    t = s.Tree(files)
    final = t.snapshot()
    snaps = {}
    for code in reversed(order):
        s.STRIPS[code](t)
        snaps[code] = t.snapshot()   # 剥掉 code 之后 = code 之前
    base = snaps[order[0]]
    # 前缀 M0..upto：状态 = “剥掉 upto 之后一项”之后的快照
    states = [(code, snaps[order[k + 1]]) for k, code in enumerate(order[:upto + 1])]
    c7_files = ("rust/server/src/main.rs", "rust/server/src/video_session.rs")
    last = dict(states[-1][1])
    with_c7 = dict(last)
    # C7 只动这两个文件；前缀里的项不碰它们（与 v1 剥掉 C7 后的状态相同），所以直接取最终版本
    for f in c7_files:
        if last[f] != snaps["C7"][f]:
            raise SystemExit(f"{f}：C7 以外的项也改了它，不能单独叠加 C7")
        with_c7[f] = final[f]
    states.append(("C7", with_c7))

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    wt = Path(tempfile.mkdtemp(prefix="mstar-v2-"))
    s.git("worktree", "add", "--detach", str(wt), "HEAD")
    try:
        s.git("config", "user.name", "mm_reuse_study", cwd=wt)
        s.git("config", "user.email", "study@localhost", cwd=wt)
        prev, n = base, 0
        for code, after in states + [("K1", None)]:
            if code == "K1":
                dst = wt / TABLE_DST
                dst.write_text(TABLE_SRC.read_text())
                s.git("add", TABLE_DST, cwd=wt)
            else:
                if after == prev:
                    continue
                for f, text in after.items():
                    path = wt / f
                    if text is None:
                        if path.exists():
                            s.git("rm", "-q", f, cwd=wt)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(text)
                        s.git("add", f, cwd=wt)
                prev = after
            s.git("commit", "-q", "-m", f"mm_reuse_study v2 {code}: {TITLES[code]}", cwd=wt)
            (out / f"{n:02d}-{code}.patch").write_text(s.git("format-patch", "-1", "--stdout", "HEAD", cwd=wt))
            n += 1
        full = s.git("diff", f"HEAD~{n}", "HEAD", cwd=wt)
        (out.parent / f"mstar-{release}-v2.patch").write_text(full)
        # 检查：整份补丁能干净地打在上游 HEAD 上，Python 能编译
        chk = Path(tempfile.mkdtemp(prefix="mstar-v2-chk-"))
        s.git("worktree", "add", "--detach", str(chk), "HEAD")
        try:
            s.git("apply", "--check", str(out.parent / f"mstar-{release}-v2.patch"), cwd=chk)
        finally:
            s.git("worktree", "remove", "--force", str(chk))
    finally:
        s.git("worktree", "remove", "--force", str(wt))
    for f in sorted(out.glob("*.patch")):
        print(f.name, sum(1 for line in f.read_text().splitlines() if line.startswith(("+", "-"))
                          and not line.startswith(("+++", "---"))), "行改动")


if __name__ == "__main__":
    sys.exit(main())
