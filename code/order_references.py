"""Reorders \\bibitem entries in main.tex to the order of first citation (IEEE sequential numbering).
Text pulled in with \\input{generated/...} is expanded so that citations inside tables and generated text count.
Usage: python code/order_references.py main.tex"""
import os, re, sys

path = sys.argv[1] if len(sys.argv) > 1 else "main.tex"
root = os.path.dirname(os.path.abspath(path))
src = open(path).read()
head, rest = src.split("\\begin{thebibliography}{99}\n", 1)
bib, tail = rest.split("\\end{thebibliography}", 1)


def expand(t):
    return re.sub(r"\\input\{([^}]+)\}",
                  lambda m: expand(open(os.path.join(root, m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))).read()),
                  t)


body = re.sub(r"(?m)^%.*$", "", expand(head))
order = []
for grp in re.findall(r"\\cite\{([^}]+)\}", body):
    for k in grp.split(","):
        k = k.strip()
        if k not in order:
            order.append(k)
items = {}
for chunk in re.split(r"(?=\\bibitem\{)", bib):
    m = re.match(r"\\bibitem\{([^}]+)\}", chunk)
    if m:
        items[m.group(1)] = chunk.rstrip("\n") + "\n"
missing = [k for k in order if k not in items]
unused = [k for k in items if k not in order]
if missing:
    sys.exit(f"cited but not in bibliography: {missing}")
if unused:
    print(f"WARNING: in bibliography but never cited (removed): {unused}")
new = head + "\\begin{thebibliography}{99}\n" + "".join(items[k] for k in order) + "\\end{thebibliography}" + tail
open(path, "w").write(new)
for i, k in enumerate(order, 1):
    print(f"[{i}] {k}")
