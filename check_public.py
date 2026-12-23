"""公開のリポジトリに送る前の点検。送るファイルに、鍵・個人の情報・データが入っていないかを見る。

使い方：python check_public.py [--words 語の一覧のファイル] [--log]
  --words：1行に1つ、入っていてはいけない語（アカウントの名前など）。このファイルはリポジトリの外に置く。
  --log：まだ送っていない commit（origin/main..HEAD）の説明の文も同じく点検する。
送るファイル（git ls-files）を全部読み、当たったら「ファイル:行：種類」だけを出して 1 で終わる（当たった値は出さない）。
"""
import argparse, re, subprocess, sys

PATTERNS = {
    "AWS の鍵": r"AKIA[0-9A-Z]{16}",
    "Stripe の鍵": r"\b(sk|rk|pk)_(live|test)_[0-9A-Za-z]{8,}",
    "GitHub の鍵": r"\b(ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,}",
    "Cloudflare などの鍵の書き方": r"(?i)(api[_-]?key|api[_-]?token|secret|password)\s*[:=]\s*['\"][^'\"\s]{8,}",
    "秘密鍵": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Slack の鍵": r"xox[abprs]-[0-9A-Za-z-]{10,}",
    "Google の鍵": r"AIza[0-9A-Za-z_\-]{35}",
    "メールアドレス": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "Mac のフォルダの場所": r"/Users/|/private/tmp/|~/work",
}
ALLOWED_FILES = {".gitignore", "README.md", "engine.py", "detect.py", "make_boxes.py", "boxes.json", "requirements.in",
                 "requirements.txt", "check_public.py", "sea.py",
                 ".github/workflows/ingest.yml", ".github/workflows/speedtest.yml", ".github/workflows/sea.yml"}

CO_AUTHOR = re.compile(r"Co-Authored-By: Claude [A-Za-z0-9 .]+ <noreply@anthropic\.com>")   # commit の説明の最後に付ける行（英数字のモデルの名前は問わない）。外すのはメールアドレスの点検だけ


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--words"); ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    words = [w.strip() for w in open(a.words)] if a.words else []
    words = [w for w in words if len(w) >= 3 or (len(w) >= 2 and not w.isascii())]   # 全角の語は2字（名字など）から見る
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True,
                           check=True).stdout.split()
    bad = 0
    for f in files:
        if f not in ALLOWED_FILES:
            print(f"{f}: 送ってよいファイルの一覧にない"); bad += 1; continue
        for n, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
            for kind, p in PATTERNS.items():
                if f != "check_public.py" and re.search(p, line):   # 自分の中の形の一覧は、形の点検だけ外す（語の点検はかける）
                    print(f"{f}:{n}: {kind}"); bad += 1
            low = line.lower()
            for w in words:
                if w.lower() in low:
                    print(f"{f}:{n}: 一覧の語"); bad += 1
    if a.log:
        msg = subprocess.run(["git", "log", "origin/main..HEAD", "--format=%B"], capture_output=True, text=True, check=True).stdout
        for n, line in enumerate(msg.splitlines(), 1):
            for kind, p in PATTERNS.items():
                if not (kind == "メールアドレス" and CO_AUTHOR.fullmatch(line)) and re.search(p, line):
                    print(f"commit の説明:{n}: {kind}"); bad += 1
            if any(w.lower() in line.lower() for w in words):
                print(f"commit の説明:{n}: 一覧の語"); bad += 1
    print("問題なし" if not bad else f"{bad} 件")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
