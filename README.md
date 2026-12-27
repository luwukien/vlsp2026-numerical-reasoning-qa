# vlsp2026-rebuild

Viết lại hệ thống Arcane (VLSP 2026) từ đầu, từng module một. Repo gốc ở `D:\Misc\sample-project\vlsp`, chỉ đọc để đối chiếu.

## Ngày 1: `src/data.py`

Chỉ cần Python, không cần GPU hay cài thêm thư viện.

1. Mở `src/data.py`, viết từng hàm từ trên xuống. Yêu cầu nằm trong docstring.
2. Sau mỗi hàm, chạy `python check_day1.py`. Script in ra ví dụ đầu tiên bị lệch.
3. Xong khi đạt 6/6.

Cố viết trước khi mở `D:\Misc\sample-project\vlsp\src\data.py`.

### Trả lời trước khi viết `make_folds`

1. Train có 1725 câu nhưng chỉ từ 79 tài liệu. Chia fold ngẫu nhiên theo câu hỏi thì điểm validation lệch thế nào?
2. Vì sao cân bằng cả modality và skeleton, không chỉ số câu?
3. Vì sao xếp tài liệu hiếm trước?
