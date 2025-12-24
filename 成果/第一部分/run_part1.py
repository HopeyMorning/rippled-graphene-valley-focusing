"""运行第一部分并捕获输出"""
import subprocess
import sys

result = subprocess.run(
    [sys.executable, 'graphene_model_corrected.py'],
    cwd=r'C:\Users\lenovo',
    capture_output=True,
    text=True,
    timeout=300
)

with open(r'C:\Users\lenovo\part1_run_output.txt', 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("STDOUT:\n")
    f.write("="*70 + "\n")
    f.write(result.stdout if result.stdout else "(no output)\n")
    f.write("\n" + "="*70 + "\n")
    f.write("STDERR:\n")
    f.write("="*70 + "\n")
    f.write(result.stderr if result.stderr else "(no errors)\n")
    f.write(f"\nExit code: {result.returncode}\n")

print(f"Exit code: {result.returncode}")
if result.returncode == 0:
    print("[OK] Part 1 completed successfully")
else:
    print(f"[ERROR] Part 1 failed with exit code {result.returncode}")
