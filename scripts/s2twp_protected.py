"""s2twp with protected words: OpenCC's phrase table rewrites ordinary words of meeting speech into their IT sense
(程序→程式, 支持→支援, 文件→檔案, 項目→專案, 對象→物件). The protected words go through s2tw (characters only).
Conversion fix of simplified sources only, no ASR correction: AliMeeting and AISHELL-4 have reference simplified text.
Usage: s2twp_protected.py --measure : compare with the current transcripts, or import protected_s2twp()."""
import argparse, glob, os, re, sys

PROTECT = ["程序", "支持", "文件", "项目", "对象"]
_RE = re.compile("(" + "|".join(PROTECT) + ")")


def protected_s2twp():
    import opencc
    full, chars = opencc.OpenCC("s2twp").convert, opencc.OpenCC("s2tw").convert
    return lambda t: "".join(chars(p) if i % 2 else full(p) for i, p in enumerate(_RE.split(t)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--measure", action="store_true"); a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import textgrid, collections
    import opencc
    old, new = opencc.OpenCC("s2twp").convert, protected_s2twp()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    tg = sorted(glob.glob("/media/big-disk-2/aishell4/*/TextGrid/*.TextGrid"))
    cnt = collections.Counter(); chars = lines = diff = 0; samples = collections.defaultdict(list)
    for p in tg:
        for tier in textgrid.TextGrid.fromFile(p).tiers:
            for iv in tier:
                t = re.sub(r"<sil>|<[^>]*>", "", iv.mark or "").strip()
                if not t: continue
                lines += 1; chars += len(t)
                hits = _RE.findall(t)
                cnt.update(hits)
                o, n = old(t), new(t)
                if o != n:
                    diff += 1
                    for h in set(hits):
                        if len(samples[h]) < 4: samples[h].append(t[:50])
    print(f"AISHELL-4 sources: {len(tg)} files, {lines} lines, {chars} chars, lines changed {diff} ({100 * diff / max(1, lines):.2f} %)")
    print("hits", dict(cnt))
    for h, s in samples.items():
        print(h, s)
