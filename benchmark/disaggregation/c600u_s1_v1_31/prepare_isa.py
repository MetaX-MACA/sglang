"""Stage the pinned C600U ISA generators. Never import the archived SGLang tree."""

import argparse
import ast
import hashlib
import io
import json
import re
import tarfile
import tempfile
from pathlib import Path

SHA256 = "3f637d08808572eec5c1081db6d69b3833ca2b432e7073fe613189d03a9defc3"
PKG = "ds41_c600u_isa"


def local_imports(source, path, modules):
    """Qualify kernel-private imports without changing Triton function bodies."""
    tree = ast.parse(source, path)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    replacements = []
    deps = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module in modules and not n.level:
            deps.add(n.module)
            new = "from ." + ast.unparse(n)[5:]
        elif isinstance(n, ast.Import) and any(a.name in modules for a in n.names):
            parts = []
            for a in n.names:
                local = a.name in modules
                if local:
                    deps.add(a.name)
                parts.append(
                    ("from . import " if local else "import ") + ast.unparse(a)
                )
            new = "; ".join(parts)
        else:
            continue
        begin = offsets[n.lineno - 1] + n.col_offset
        end = offsets[n.end_lineno - 1] + n.end_col_offset
        replacements.append((begin, end, new.encode()))
    for begin, end, new in sorted(replacements, reverse=True):
        source = source[:begin] + new + source[end:]
    # The legacy ISA emitter also reads selected function definitions as
    # source (e.g. wave8). Those dependencies have no import statement.
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "symbols"
            and n.args
            and isinstance(n.args[0], ast.Constant)
        ):
            name = n.args[0].value
            if isinstance(name, str):
                if name not in modules:
                    raise ValueError(f"Missing ISA source dependency {name} in {path}")
                deps.add(name)
    compile(source, path, "exec")
    return source, deps


def stage(bundle, dest):
    data = bundle.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected ISA archive digest for {bundle}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.startswith("vendor/decode/"):
                continue
            name = entry.name.removeprefix("vendor/decode/")
            if re.fullmatch(
                r"[A-Za-z0-9_]+\.py|asm/[A-Za-z0-9_]+\.s|envelope\.s\.in|kernels\.json",
                name,
            ):
                files[name] = archive.extractfile(entry).read()
    # Instructions and all PT_LOAD bytes were compared with the pinned
    # reference. LLD embeds the new toolchain version in .comment.
    registry = json.loads(files["kernels.json"])
    lock = json.loads(Path(__file__).with_name("isa-v1.json").read_text())
    for key, spec in registry["images"].items():
        record = lock[key]
        if spec["sha256"] != record["asm"] or spec["elf_sha256"] != record["old"]:
            raise ValueError(f"Unexpected input hashes for {key}")
        spec["elf_sha256"] = record["v1"]
    files["kernels.json"] = json.dumps(registry, indent=2).encode()
    modules = {name[:-3] for name in files if name.endswith(".py")}
    todo = {
        "stack",
        "decode",
        "candidate",
        "stream_plan",
        "active_rows",
        "xkernel",
        "leanwin",
    }
    used = set()
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp)
        (target / "asm").mkdir()
        (target / "bin").mkdir()
        (target / "__init__.py").touch()
        for name, data in files.items():
            if not name.endswith(".py"):
                (target / name).write_bytes(data)
        while todo:
            mod = todo.pop()
            path = mod + ".py"
            body, deps = local_imports(files[path], path, modules)
            (target / path).write_bytes(body)
            used.add(mod)
            todo |= deps - used
        (target / "source.sha256").write_text(SHA256 + "\n")
        # TemporaryDirectory uses 0700. Match the enclosing package's
        # read/execute bits for an unprivileged launcher after image build.
        target.chmod(0o700 | (dest.stat().st_mode & 0o055))
        target.rename(dest / PKG)
    print(f"Staged {len(used)} ISA modules in {dest / PKG}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    stage(args.archive, args.dest)
