"""Ngày 1: đọc dữ liệu, parse program, skeleton, chia fold.

Hàm có `raise NotImplementedError` là phần của bạn. Viết từ trên xuống,
sau mỗi hàm chạy: python check_day1.py
"""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ARITHMETIC_OPERATIONS = {"add", "subtract", "multiply", "divide", "exp", "greater"}
TABLE_OPERATIONS = {"table_max", "table_min", "table_sum", "table_average"}
CHART_OPERATIONS = {"chart_at", "chart_max", "chart_min", "chart_sum", "chart_average", "chart_total"}


# ---------- Đọc file (đã viết sẵn) ----------

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_chart_cards(path):
    return {row["image"]: row["parsed"] for row in load_jsonl(path)}


# ---------- 1. Parser ----------

def split_top_level(text):
    """Cắt chuỗi tại các dấu ';' KHÔNG nằm trong ngoặc.

    'add(1; 2); divide(#0; 3)'  -> ['add(1; 2)', 'divide(#0; 3)']
    'Table 1; Đầu tư công (%)'  -> ['Table 1', 'Đầu tư công (%)']

    - Mỗi phần được strip khoảng trắng, phần rỗng thì bỏ.
    - Ngoặc không cân bằng (thừa '(' hoặc thừa ')') -> raise ValueError.
    """
    depth = 0
    parts = []
    current = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced closing parenthesis in {text}")
        if depth == 0 and ch == ";":
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
        else:
            current.append(ch)
    if depth != 0:
        raise ValueError(f"Unbalanced closing parenthesis in {text}")
    if depth == 0:
        part = "".join(current).strip()
        if part:
            parts.append(part)
    return parts


def parse_program(program):
    """Đổi chuỗi program thành danh sách (tên phép tính, danh sách tham số).

    'add(1; 2); divide(#0; 3)' -> [('add', ['1', '2']), ('divide', ['#0', '3'])]

    - Xuống dòng cũng là dấu ngăn bước, giống ';'.
    - Tên phép tính chỉ gồm chữ thường a-z và '_'. Ở đây chưa cần kiểm tra
      phép tính có tồn tại hay không.
    - Bước không có dạng ten(...) -> raise ValueError.
    """
    steps = []
    for step in split_top_level(program.replace("\n", ";")):
        match = re.fullmatch(r"([a-z_]+)\((.*)\)", step, re.DOTALL)
        if match is None:
            raise ValueError(f"Bước không đúng dạng ten(...): {step!r}")
        op, inside = match.groups()
        steps.append((op, split_top_level(inside)))
    return steps


# ---------- 2. Skeleton và modality ----------

def program_skeleton(program):
    """Bỏ giá trị cụ thể, chỉ giữ cấu trúc.

    'chart_at(Image 1; P/B; Jul-21; none); subtract(#0; 2.1)'
        -> 'chart_at(S;L;L;none); subtract(#0;N)'

    - Phép số học: giữ nguyên '#k' và các hằng '1', '100', '1000'; còn lại -> 'N'.
    - Phép đọc bảng/biểu đồ: tham số đầu -> 'S'; các tham số sau -> 'none' nếu là
      none (không phân biệt hoa thường), ngược lại -> 'L'.
    - Tham số nối bằng ';' (không có dấu cách), các bước nối bằng '; '.
    """
    steps = []
    for op, args in parse_program(program):
        new_args = []
        if op in ARITHMETIC_OPERATIONS:
            for a in args:
                if re.fullmatch(r"#\d+", a) or a in {"1", "100", "1000"}:
                    new_args.append(a)
                else:
                    new_args.append("N")
        else:
            new_args.append("S")
            for a in args[1:]:
                new_args.append("none" if a.lower() == "none" else "L")
        steps.append(f"{op}({';'.join(new_args)})")
    return "; ".join(steps)


def modality(record):
    """Câu hỏi lấy số từ đâu, dựa trên record['qa']['program'].

    Ghép bằng '+', đúng thứ tự này, các phần có mặt:
    - 'chart'   : có phép đọc biểu đồ
    - 'table'   : có phép đọc bảng
    - 'literal' : có phép số học nhận trực tiếp một số viết ra, ví dụ '12',
                  '-3.5', '16%' (tính cả hằng như 100; '#0' thì không tính)
    Không có phần nào -> 'literal-only'.
    """
    has_chart = has_table = has_literal = False
    for op, args in parse_program(record["qa"]["program"]):
        if op in CHART_OPERATIONS:
            has_chart = True
        elif op in TABLE_OPERATIONS:
            has_table = True
        elif any(re.fullmatch(r"-?\d+(\.\d+)?%?", a) for a in args):
            has_literal = True
    parts = [name for name, present in
             [("chart", has_chart), ("table", has_table), ("literal", has_literal)] if present]
    return "+".join(parts) or "literal-only"


# ---------- 3. Chia fold ----------

def document_key(record):
    """Mã của tài liệu gốc: hai câu có cùng ảnh và cùng bảng -> cùng mã.

    Mã được dùng để phân định khi hòa trong make_folds, nên phải khớp từng ký tự:
    1. images: các GIÁ TRỊ của record['images'], đã sort.
    2. tables: sha256 hexdigest (utf-8) của từng GIÁ TRỊ trong record['tables'], đã sort.
    3. json.dumps({'images': ..., 'tables': ...}, ensure_ascii=False, sort_keys=True)
    4. sha256 hexdigest (utf-8) của chuỗi đó, lấy 16 ký tự đầu.
    Record có thể thiếu 'images' hoặc 'tables': coi như rỗng.
    """
    def sha256(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    content = {
        "images": sorted(record.get("images", {}).values()),
        "tables": sorted(sha256(table) for table in record.get("tables", {}).values()),
    }
    return sha256(json.dumps(content, ensure_ascii=False, sort_keys=True))[:16]


def make_folds(records):
    """Chia 5 fold theo tài liệu. Trả về {qid: số fold 0-4}.

    Ý tưởng: xếp tài liệu "khó xếp" trước; mỗi tài liệu vào fold đang cần nó nhất.

    1. Gom câu hỏi theo document_key.
    2. Đếm đặc trưng của mỗi tài liệu bằng Counter:
       - 'modality:<modality>'  : số câu thuộc modality đó
       - 'skeleton:<skeleton>'  : số câu thuộc skeleton đó. Chỉ giữ 20 skeleton phổ
         biến nhất (Counter.most_common), còn lại gộp vào 'skeleton:<other>'
       - 'questions' = số câu, 'documents' = 1
    3. total[t] = tổng đặc trưng t trên mọi tài liệu; target[t] = total[t] / 5.
    4. Độ hiếm của tài liệu = tổng của (số lượng / total[t]) trên các đặc trưng t của
       nó, trừ 'questions'. Thứ tự xếp: hiếm nhất trước; hòa thì nhiều câu hơn trước;
       vẫn hòa thì document_key nhỏ hơn trước.
    5. Lần lượt đặt từng tài liệu vào fold có chi phí thấp nhất:
         lệch(fold) = tổng trên mọi t của ((fold[t] - target[t]) / max(target[t], 1))^2
         chi phí    = lệch(fold sau khi thêm) - lệch(fold hiện tại)
       Hòa thì chọn fold đang ít câu hơn, vẫn hòa thì số fold nhỏ hơn.
       Cộng hiệu của từng t ngay trong một vòng lặp, để sai số làm tròn giống bản gốc.
    """
    n_folds = 5

    # 1. gom câu hỏi theo tài liệu
    docs = defaultdict(list)
    for r in records:
        docs[document_key(r)].append(r)

    # 2. đặc trưng của mỗi tài liệu
    skeletons = Counter(program_skeleton(r["qa"]["program"]) for r in records)
    common = {s for s, _ in skeletons.most_common(20)}
    features = {}
    for key, rows in docs.items():
        f = Counter()
        for r in rows:
            s = program_skeleton(r["qa"]["program"])
            f["modality:" + modality(r)] += 1
            f["skeleton:" + (s if s in common else "<other>")] += 1
        f["questions"] = len(rows)
        f["documents"] = 1
        features[key] = f

    # 3. mỗi fold nên có 1/5 tổng của từng đặc trưng
    total = Counter()
    for f in features.values():
        total.update(f)
    target = {t: n / n_folds for t, n in total.items()}

    # 4. tài liệu hiếm xếp trước, khi các fold còn nhiều chỗ để chọn
    def rarity(key):
        return sum(n / total[t] for t, n in features[key].items() if t != "questions")

    order = sorted(docs, key=lambda key: (-rarity(key), -len(docs[key]), key))

    # 5. đặt từng tài liệu vào fold đang cần nó nhất
    fold_totals = [Counter() for _ in range(n_folds)]

    def cost(i, f):
        now = fold_totals[i]
        change = 0
        for t, goal in target.items():
            scale = max(goal, 1.0)
            change += ((now[t] + f[t] - goal) / scale) ** 2 - ((now[t] - goal) / scale) ** 2
        return change, now["questions"], i

    folds = {}
    for key in order:
        best = min(range(n_folds), key=lambda i: cost(i, features[key]))
        fold_totals[best].update(features[key])
        for r in docs[key]:
            folds[r["qid"]] = best
    return folds
