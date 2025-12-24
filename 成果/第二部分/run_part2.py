"""捕获第二部分输出"""
import subprocess
import sys

result = subprocess.run(
    [sys.executable, 'graphene_band_from_file.py'],
    cwd=r'C:\Users\lenovo',
    capture_output=True,
    text=True,
    timeout=300
)

with open(r'C:\Users\lenovo\band_final_output.txt', 'w', encoding='utf-8') as f:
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
