"""Đóng gói src/ hiện tại vào colab_train.ipynb: python make_notebook.py  (chạy lại mỗi khi sửa src/)"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent

INTRO = """# Train writer (rebuild): fold 0, seed 0

1. Runtime -> Change runtime type -> **A100**. Drive cần có `MyDrive/vlsp/vlsp_data_colab.zip` (đã tải lên lần trước).
2. Runtime -> **Run all**, cho phép truy cập Drive.
3. Chờ đến khi thấy **`SMOKE OK`** và đọc ước lượng giờ, rồi mới đi ngủ. Giữ tab mở, máy không sleep.

Kết quả nằm ở `MyDrive/vlsp/rebuild_runs`. Checkpoint lưu mỗi 60 bước; nếu bị ngắt, Run all lại là train tiếp.
Ô cuối **tự ngắt máy Colab** khi chạy xong hoặc lỗi, để không tốn thêm compute unit (trừ khi lỗi trong 15 phút đầu)."""

SETUP = """import os, subprocess
from google.colab import drive
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print(gpu)
assert 'A100' in gpu or 'L4' in gpu or 'H100' in gpu, 'Hãy chọn GPU A100'
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/vlsp'
assert os.path.exists(f'{DRIVE}/vlsp_data_colab.zip'), 'Không thấy MyDrive/vlsp/vlsp_data_colab.zip'
os.makedirs(f'{DRIVE}/rebuild_runs', exist_ok=True)
if not os.path.exists('/content/vlsp'):
    !git clone -q https://github.com/lducc/vlsp /content/vlsp
    !git -C /content/vlsp checkout -q b38c21c
if not os.path.exists('/content/vlsp/VLSP/train.json'):
    !unzip -q -o {DRIVE}/vlsp_data_colab.zip -d /content/vlsp
assert os.path.exists('/content/vlsp/VLSP/train.json') and os.path.exists('/content/vlsp/cards/train_cards.jsonl')
os.makedirs('/content/rebuild/src', exist_ok=True)
if not os.path.islink('/content/rebuild/runs'):
    os.symlink(f'{DRIVE}/rebuild_runs', '/content/rebuild/runs')
os.environ['VLSP_ORIGINAL'] = '/content/vlsp'
os.environ['UV_SYSTEM_PYTHON'] = '1'
os.chdir('/content/rebuild')"""

INSTALL = """!bash /content/vlsp/install_unsloth.sh
# hai gói này của Colab được build cho torch mới hơn, làm `import unsloth` lỗi ở lần chạy trước
!pip uninstall -y -q torchcodec torchaudio
r = subprocess.run(['python', '-c', 'import unsloth, trl, causal_conv1d; print("IMPORT OK")'], capture_output=True, text=True)
print(r.stdout[-500:])
assert r.returncode == 0, r.stderr[-3000:]"""

SMOKE = """%cd /content/rebuild
!bash -c "set -o pipefail; python -m src.main smoke 2>&1 | tee /content/smoke.log"
assert 'SMOKE OK' in open('/content/smoke.log').read(), 'Chạy thử lỗi: đọc log ở trên, đừng để qua đêm'"""

TRAIN = """import os, time
from google.colab import drive, runtime
os.chdir('/content/rebuild')
assert os.path.exists('src/main.py') and os.path.exists('runs/'), 'Hãy chạy các ô phía trên trước'
start = time.time()
JOBS = ['0 0 3']   # FOLD SEED EPOCHS. Thêm 'all 0 3' nếu muốn train tiếp trên toàn bộ dữ liệu
try:
    for job in JOBS:
        log = f"runs/log_{job.replace(' ', '_')}.txt"
        !bash -c "python -u -m src.main {job} 2>&1 | tee -a {log}"
finally:
    if time.time() - start > 900:   # hỏng trong 15 phút đầu thì giữ máy lại để sửa
        drive.flush_and_unmount()   # đợi ghi xong lên Drive
        time.sleep(10)
        runtime.unassign()          # trả máy, ngừng tính compute unit"""

cells = [new_markdown_cell(INTRO), new_code_cell(SETUP)]
for name in ("__init__", "bridge", "writer", "main"):
    source = (HERE / f"src/{name}.py").read_text(encoding="utf-8")
    cells.append(new_code_cell(f"%%writefile /content/rebuild/src/{name}.py\n{source or '# package'}"))
cells += [new_code_cell(INSTALL), new_code_cell(SMOKE), new_code_cell(TRAIN)]

nb = new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"gpuType": "A100"},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbformat.validate(nb)
nbformat.write(nb, HERE / "colab_train.ipynb")
print("wrote colab_train.ipynb")
