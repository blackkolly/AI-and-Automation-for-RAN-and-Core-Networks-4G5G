import py_compile, glob, os
root = os.getcwd()
pattern = "**/*.py"
files = glob.glob(pattern, recursive=True)
errors = []
for f in files:
    if "__init__" in f:
        continue
    try:
        py_compile.compile(f, doraise=True)
    except py_compile.PyCompileError as e:
        errors.append(f"{f}: {e}")
if errors:
    for e in errors:
        print("FAIL:", e)
else:
    print(f"OK: All {len(files)} files passed syntax check")
