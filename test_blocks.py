import re, sys, traceback, io, contextlib
src = open("guide.md").read()
blocks = re.findall(r"```python\n(.*?)```", src, re.S)
ns = {}
import os; os.makedirs("run", exist_ok=True); os.chdir("run")
for i, b in enumerate(blocks):
    if "# not run here" in b:
        print(f"[{i}] skipped"); continue
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(b, f"block{i}", "exec"), ns)
        out = buf.getvalue().strip().splitlines()
        print(f"[{i}] ok  | " + (out[-1][:110] if out else ""))
    except Exception:
        print(f"[{i}] FAIL\n{b[:300]}"); traceback.print_exc(); sys.exit(1)
