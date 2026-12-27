"""So src/data.py của bạn với bản gốc: python check_day1.py

Chỉ ĐỌC repo gốc, mặc định ở D:/Misc/sample-project/vlsp. Nếu để chỗ khác, đặt biến môi trường VLSP_ORIGINAL.
"""
import importlib.util
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True  # không tạo __pycache__ trong repo gốc
sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ORIGINAL = Path(os.environ.get("VLSP_ORIGINAL", "D:/Misc/sample-project/vlsp"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(fn, x):
    """Kết quả của fn(x); ValueError cũng là một kết quả hợp lệ để so."""
    try:
        return fn(x)
    except NotImplementedError:
        raise
    except ValueError:
        return "ValueError"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def compare(name, cases, show=lambda x: x):
    """So từng trường hợp, in ra chỗ lệch đầu tiên."""
    bad = [(x, got, want) for x in cases
           if (got := run(getattr(mine, name), x)) != (want := run(getattr(gold, name), x))]
    if not bad:
        return f"khớp {len(cases)} trường hợp"
    x, got, want = bad[0]
    raise AssertionError(f"lệch {len(bad)}/{len(cases)} trường hợp. Ví dụ đầu tiên:\n"
                         f"      vào     : {show(x)!r}\n      của bạn : {got!r}\n      bản gốc : {want!r}")


def check_folds():
    got, want = mine.make_folds(train), gold.make_folds(train)
    if not isinstance(got, dict) or set(got) != set(want):
        raise AssertionError("phải trả về dict có đủ mọi qid, không thừa không thiếu")
    if set(got.values()) != set(range(5)):
        raise AssertionError(f"số fold phải là 0-4, đang có {sorted(set(got.values()), key=str)}")
    folds_of = defaultdict(set)
    for r in train:
        folds_of[gold.document_key(r)].add(got[r["qid"]])
    leaked = sum(len(f) > 1 for f in folds_of.values())
    if leaked:
        raise AssertionError(f"rò rỉ: {leaked}/{len(folds_of)} tài liệu nằm ở nhiều fold")
    sizes = [n for _, n in sorted(Counter(got.values()).items())]
    diff = sum(got[q] != want[q] for q in want)
    if diff:
        raise AssertionError(f"không rò rỉ, nhưng {diff}/{len(want)} câu khác fold với bản gốc. Số câu mỗi fold: {sizes}")
    return f"khớp {len(want)} câu, số câu mỗi fold: {sizes}"


if not (ORIGINAL / "src/data.py").exists():
    sys.exit(f"Không thấy repo gốc ở {ORIGINAL}. Hãy đặt biến môi trường VLSP_ORIGINAL.")
gold = load_module("gold_data", ORIGINAL / "src/data.py")
mine = load_module("my_data", HERE / "src/data.py")

train = gold.load_json(ORIGINAL / "VLSP/train.json")
labelled = train + gold.load_json(ORIGINAL / "public_test.json")
records = labelled + gold.load_json(ORIGINAL / "private_test.json")
programs = [r["qa"]["program"] for r in labelled]

SPLIT_CASES = ["", " ; ", "a; b;", "a;; b", "f(1; 2); g(3; 4)", "Table 1; Tỷ lệ (a; b); none", "f(g(1; 2); 3); h", "f(1", "f 1)", ")("]
PARSE_CASES = ["", "add(1; 2)", "add(1; 2)\ndivide(#0; 3)", "add(1; 2);", "add 1 2", "Add(1; 2)", "add(1; 2) x", "add(1; 2", "la(1; 2)"]
SKELETON_CASES = ["divide(#0; 1)", "multiply(#0; 100)", "multiply(1000; 100.0)", "table_max(Table 1; a; NONE; none)"]
extra = [{"qa": {"program": p}} for p in ("greater(#0; #0)", "add(16%; -3.5)", "add(1,5; x)")]

CHECKS = [
    ("split_top_level", lambda: compare("split_top_level", SPLIT_CASES + programs)),
    ("parse_program", lambda: compare("parse_program", PARSE_CASES + programs)),
    ("program_skeleton", lambda: compare("program_skeleton", SKELETON_CASES + programs)),
    ("modality", lambda: compare("modality", extra + labelled, lambda r: r["qa"]["program"])),
    ("document_key", lambda: compare("document_key", [{}] + records, lambda r: r.get("qid", r))),
    ("make_folds", check_folds),
]

passed = 0
for name, check in CHECKS:
    try:
        print(f"[ĐẠT ] {name}: {check()}")
        passed += 1
    except NotImplementedError:
        print(f"[CHƯA] {name}: chưa viết xong (hàm này hoặc hàm nó gọi tới)")
    except AssertionError as e:
        print(f"[SAI ] {name}: {e}")
    except Exception as e:
        print(f"[LỖI ] {name}: {type(e).__name__}: {e}")
print(f"\n{passed}/{len(CHECKS)} hàm đạt" + (" - xong Ngày 1!" if passed == len(CHECKS) else ""))
sys.exit(passed != len(CHECKS))
