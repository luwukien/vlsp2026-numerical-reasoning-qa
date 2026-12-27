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
    raise NotImplementedError


def parse_program(program):
    """Đổi chuỗi program thành danh sách (tên phép tính, danh sách tham số).

    'add(1; 2); divide(#0; 3)' -> [('add', ['1', '2']), ('divide', ['#0', '3'])]

    - Xuống dòng cũng là dấu ngăn bước, giống ';'.
    - Tên phép tính chỉ gồm chữ thường a-z và '_'. Ở đây chưa cần kiểm tra
      phép tính có tồn tại hay không.
    - Bước không có dạng ten(...) -> raise ValueError.
    """
    raise NotImplementedError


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
    raise NotImplementedError


def modality(record):
    """Câu hỏi lấy số từ đâu, dựa trên record['qa']['program'].

    Ghép bằng '+', đúng thứ tự này, các phần có mặt:
    - 'chart'   : có phép đọc biểu đồ
    - 'table'   : có phép đọc bảng
    - 'literal' : có phép số học nhận trực tiếp một số viết ra, ví dụ '12',
                  '-3.5', '16%' (tính cả hằng như 100; '#0' thì không tính)
    Không có phần nào -> 'literal-only'.
    """
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError
