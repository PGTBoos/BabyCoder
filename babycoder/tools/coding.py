"""
babycoder.tools.coding

AGENT CODER toolkit: everything that changes code, plus everything that reads
it. Confined to the calling agent's Workspace, backed up before every write;
run_command asks a human first.

Paths starting with @label/ reach a read-only folder of another agent (see
Workspace.read_roots). Every write resolves with write=True, so a write there
is refused before anything is touched.
"""

import ast
import fnmatch
import json
import os
import pydoc
import re
import subprocess

from ..advisories import advised
from ..backends import _is_python, _resolve_backend
from ..core import (MAX_READ_BYTES, P, _changed_since_seen, _closest_line_hint, _full_path,
                    _mark_seen, _read_source, _soft_not_found, _write_source, console, tool, ws)

_PATH = P("string")
_OPT_PATH = P("string", optional=True)
_LANG = P("string", "Optional override, e.g. python, csharp, typescript", optional=True)
_SCOPE = P("string", "Class name, for a method; Outer.Inner for a nested class", optional=True)


def _inside(full, root):
    return full == root or full.startswith(root + os.sep)


def _walk_files(root):
    """Every non-hidden file under root, as (real path, display path). A
    symlink pointing outside root is skipped: os.walk does not follow
    directory links, but it happily lists a file link to /etc/passwd, and
    search_files used to open it and return the contents."""
    w = ws()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            if fname.startswith("."):
                continue
            real = os.path.realpath(os.path.join(dirpath, fname))
            if _inside(real, root):
                yield real, w.display(real)


@tool("Read a whole file's raw content (capped at 256 KB).", path=_PATH)
def read_file(path):
    full = _full_path(path)
    if not os.path.exists(full):
        return f"ERROR: {path} does not exist"
    if not os.path.isfile(full):
        return f"ERROR: {path} is not a file"
    size = os.path.getsize(full)
    # Cap by bytes before decoding, so multi-byte text cannot slip past it.
    with open(full, "rb") as f:
        content = f.read(MAX_READ_BYTES).decode("utf-8", errors="replace")
    if size > MAX_READ_BYTES:
        content += f"\n\n[TRUNCATED: file is {size} bytes, showing first {MAX_READ_BYTES}]"
    _mark_seen(full)
    return content


@tool("Create or overwrite a file with given content (a backup is taken first).",
      path=_PATH, content=P("string"))
@advised
def write_file(path, content):
    # The symbol tools re-read the file on every call, so they always edit
    # the current version. write_file replaces it wholesale from whatever the
    # model remembers, so it is the one that can lose someone else's change.
    if _changed_since_seen(path):
        return (f"ERROR: {path} changed since you last read it (another agent or a person "
                f"edited it). read_file it again and redo your change on the current version.")
    _write_source(path, content)
    return f"OK: wrote {len(content)} chars to {path}"


def list_dir(path="."):
    full = _full_path(path or ".")
    if not os.path.exists(full):
        return f"ERROR: {path} does not exist"
    if not os.path.isdir(full):
        return f"ERROR: {path} is not a directory"
    entries = sorted(e for e in os.listdir(full) if not e.startswith("."))
    return "\n".join(entries) if entries else "(empty)"


@tool("Search file contents for a substring or regex.",
      pattern=P("string"), path=_OPT_PATH,
      regex=P("boolean", optional=True), max_results=P("integer", optional=True))
def search_files(pattern, path=".", regex=False, max_results=100):
    root = _full_path(path or ".")
    if not os.path.exists(root):
        return f"ERROR: {path} does not exist"
    try:
        matcher = re.compile(pattern if regex else re.escape(pattern))
    except re.error as exc:
        return f"ERROR: bad pattern: {exc}"
    results = []
    for real, shown in _walk_files(root):
        try:
            with open(real, "r", encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    if matcher.search(line):
                        results.append(f"{shown}:{i}: {line.rstrip()}")
                        if len(results) >= max_results:
                            return "\n".join(results) + f"\n... (truncated at {max_results})"
        except OSError:
            continue
    return "\n".join(results) if results else "(no matches)"


def _replace(source, old_str, new_str, count):
    occurrences = source.count(old_str)
    if count is not None and count >= 0:
        return source.replace(old_str, new_str, count), min(count, occurrences)
    return source.replace(old_str, new_str), occurrences


@tool("Literal find-replace within one file, not symbol-aware. For updating a call "
      "pattern written the same way each time it appears. Python files are "
      "syntax-checked before committing.",
      path=_PATH, old_str=P("string"), new_str=P("string"),
      count=P("integer", "max replacements, omit for all", optional=True))
@advised
def replace_in_file(path, old_str, new_str, count=-1):
    _full_path(path, write=True)   # refuse a read-only folder before reading it
    source = _read_source(path)
    if old_str not in source:
        return _soft_not_found(f"text in {path}", old_str, _closest_line_hint(source, old_str))
    new_source, replaced = _replace(source, old_str, new_str, count)
    if _is_python(path):
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: replacement would produce invalid syntax at line {exc.lineno}: {exc.msg}"
    _write_source(path, new_source)
    return f"OK: replaced {replaced} occurrence(s) in {path}"


@tool("The same literal find-replace applied across every matching file under a "
      "folder (default: whole project). Use when a signature or call pattern changed "
      "and every call site needs the same update. A file is skipped, not partially "
      "written, if it would break Python syntax.",
      old_str=P("string"), new_str=P("string"), path=_OPT_PATH,
      file_glob=P("string", "e.g. *.py to restrict which files are touched", optional=True),
      count_per_file=P("integer", "max replacements per file, omit for all", optional=True))
def replace_in_project(old_str, new_str, path=".", file_glob=None, count_per_file=-1):
    root = _full_path(path or ".", write=True)
    if not os.path.exists(root):
        return f"ERROR: {path} does not exist"
    results, total = [], 0
    for real, rel in _walk_files(root):
        if file_glob and not fnmatch.fnmatch(os.path.basename(real), file_glob):
            continue
        try:
            source = _read_source(rel)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if old_str not in source:
            continue
        new_source, replaced = _replace(source, old_str, new_str, count_per_file)
        if _is_python(rel):
            try:
                ast.parse(new_source)
            except SyntaxError as exc:
                results.append(f"{rel}: SKIPPED, would break syntax at line {exc.lineno}: {exc.msg}")
                continue
        _write_source(rel, new_source)
        total += replaced
        results.append(f"{rel}: replaced {replaced}")
    if not results:
        return f"(no matches for '{old_str}' under {path})"
    return f"OK: {total} total replacement(s) across {len(results)} file(s)\n" + "\n".join(results)


@tool("Apply deterministic code formatting (black, for Python).", path=_PATH)
@advised
def format_file(path):
    if not os.path.exists(_full_path(path, write=True)):
        return f"ERROR: {path} does not exist"
    if not _is_python(path):
        return f"ERROR: formatting for {os.path.splitext(path)[1] or 'this file type'} not implemented yet"
    try:
        import black
    except ImportError:
        return "ERROR: black is not installed (pip install black) to enable formatting"
    source = _read_source(path)
    try:
        formatted = black.format_str(source, mode=black.Mode())
    except Exception as exc:
        return f"ERROR: could not format {path}: {type(exc).__name__}: {exc}"
    if formatted == source:
        return f"OK: {path} already formatted"
    _write_source(path, formatted)
    return f"OK: formatted {path}"


REQUIREMENTS_PATH = "requirements.txt"


def list_dependencies(language=None):
    if (language or "python") != "python":
        return f"ERROR: dependency listing for {language} not implemented yet"
    if not os.path.exists(_full_path(REQUIREMENTS_PATH)):
        return "(no requirements.txt found)"
    return _read_source(REQUIREMENTS_PATH)


@tool("Add a dependency to the project's dependency file.",
      name=P("string"), version=P("string", optional=True), language=_LANG)
def add_dependency(name, version=None, language=None):
    if (language or "python") != "python":
        return f"ERROR: dependency management for {language} not implemented yet"
    existing = _read_source(REQUIREMENTS_PATH) if os.path.exists(_full_path(REQUIREMENTS_PATH)) else ""
    for line in existing.splitlines():
        if re.split(r"[=<>!~\[]", line.strip())[0] == name:
            return f"ERROR: {name} already listed in requirements.txt (as '{line.strip()}')"
    entry = f"{name}=={version}" if version else name
    if existing and not existing.endswith("\n"):
        existing += "\n"
    _write_source(REQUIREMENTS_PATH, existing + entry + "\n")
    return f"OK: added '{entry}' to requirements.txt"


@tool("Offline documentation lookup for a stdlib or installed symbol, e.g. "
      "'os.path.join'. No network call. Use this before guessing the signature of "
      "an unfamiliar call.",
      symbol=P("string"), language=_LANG)
def lookup_symbol_docs(symbol, language=None):
    if (language or "python") != "python":
        return f"ERROR: docs lookup for {language} not implemented yet"
    try:
        text = pydoc.render_doc(symbol, renderer=pydoc.plaintext)
    except Exception as exc:
        return f"ERROR: could not find docs for '{symbol}': {type(exc).__name__}: {exc}"
    return text if len(text) <= 3000 else text[:3000] + "\n... (truncated)"


def _ask_at_terminal(command, cwd):
    print(f"\n[AGENT WANTS TO RUN]: {command}")
    print(f"[WORKING DIRECTORY]: {cwd}")
    try:
        return input("Allow this command to run? [y/N]: ").strip().lower() == "y"
    except EOFError:
        return False   # nobody at the terminal: fail closed


@tool("Propose a shell command. Requires explicit human approval before it runs; "
      "never assume it ran just because you called this.",
      command=P("string"))
def run_command(command):
    cwd = ws().workdir
    # The only tool that has to ask a person something. It goes through the
    # console's approve hook when one is registered, so a room, a UI or a
    # test decides how that question is asked instead of this tool calling
    # input() itself.
    approve = console.approve or _ask_at_terminal
    if not approve(command, cwd):
        return "DECLINED: user did not approve running this command"
    try:
        result = subprocess.run(command, shell=True, cwd=cwd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 60s"
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"
    output = f"exit_code={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    missing = re.search(r"No module named '([\w.]+)'", result.stderr)
    if missing:
        output += (f"\n\nSUGGESTION: '{missing.group(1)}' isn't installed. Use add_dependency, "
                   "then 'pip install -r requirements.txt' (with approval) before retrying.")
    return output


def list_backups():
    manifest = ws().backup_manifest
    if not os.path.exists(manifest):
        return "(no backups)"
    out = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in reversed([l.strip() for l in f if l.strip()]):
            try:
                entry = json.loads(line)
                if entry.get("created"):
                    continue   # a creation marker for checkpoint, nothing to restore
                out.append(f"{entry['backup']}  ->  {entry['original']}")
            except (json.JSONDecodeError, KeyError):
                continue
    return "\n".join(out) if out else "(no backups)"


@tool("Restore a file from a backup name returned by list(target='backups').", name=P("string"))
def restore_backup(name):
    w = ws()
    if not name or any(s in name for s in (os.sep, "/", "\\")) or name in (".", ".."):
        return f"ERROR: invalid backup name: {name}"
    if not os.path.exists(w.backup_manifest):
        return "ERROR: no backups recorded"
    original = None
    with open(w.backup_manifest, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("backup") == name:
                original = entry.get("original")
    if original is None:
        return f"ERROR: backup {name} not found in manifest"
    src = os.path.join(w.backup_dir, name)
    if not os.path.isfile(src):
        return f"ERROR: backup file {name} is missing on disk"
    try:
        with open(src, "r", encoding="utf-8") as f:
            _write_source(original, f.read())
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"
    return f"OK: restored {original} from {name}"


def _manifest_entries():
    manifest = ws().backup_manifest
    if not os.path.exists(manifest):
        return []
    entries = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                entries.append({})   # keep the count right, so checkpoint numbers hold
    return entries


@tool("Group several edits into one change you can undo. Call without arguments before "
      "a change that spans several edits or files: it returns a checkpoint number. If the "
      "change turns out wrong, call again with rollback_to=that number to put every file "
      "back as it was, and remove files created since.",
      rollback_to=P("integer", "a number returned by an earlier checkpoint()", optional=True))
# Not @advised: that looks for a path argument, and this tool has none.
def checkpoint(rollback_to=None):
    # Every write already leaves a backup in the manifest, in order. A
    # checkpoint is just a position in that list; rolling back means, for
    # each file touched after it, going back to its FIRST backup after it.
    entries = _manifest_entries()
    if rollback_to is None:
        return f"OK: checkpoint {len(entries)}. Roll back with checkpoint(rollback_to={len(entries)})."
    if not 0 <= rollback_to <= len(entries):
        return f"ERROR: no checkpoint {rollback_to} (valid: 0 to {len(entries)})"
    first = {}
    for entry in entries[rollback_to:]:
        if entry.get("original") and entry["original"] not in first:
            first[entry["original"]] = entry
    if not first:
        return f"OK: nothing changed since checkpoint {rollback_to}"
    done = []
    for path, entry in first.items():
        try:
            if entry.get("created"):
                full = _full_path(path, write=True)
                if os.path.exists(full):
                    os.remove(full)
                done.append(f"{path}: removed (created after the checkpoint)")
            else:
                with open(os.path.join(ws().backup_dir, entry["backup"]), "r", encoding="utf-8") as f:
                    _write_source(path, f.read())
                done.append(f"{path}: restored")
        except (OSError, ValueError, KeyError) as exc:
            done.append(f"{path}: FAILED, {type(exc).__name__}: {exc}")
    return f"OK: rolled back to checkpoint {rollback_to}\n" + "\n".join(done)


# -- language-routed tools --------------------------------------------------

def list_symbols(path, language=None):
    return _resolve_backend(path, language).list_symbols(path)


def list_imports(path, language=None):
    return _resolve_backend(path, language).list_imports(path)


@tool("Read the full source of one named function, class, or method.",
      path=_PATH, name=P("string"), scope=_SCOPE, language=_LANG)
def read_symbol(path, name, scope=None, language=None):
    return _resolve_backend(path, language).read_symbol(path, name, scope)


@tool("Replace a function/class/method by name with new code. Validated before it "
      "is committed; an invalid edit is rolled back.",
      path=_PATH, name=P("string"), new_code=P("string"), scope=_SCOPE, language=_LANG)
@advised
def update_symbol(path, name, new_code, scope=None, language=None):
    return _resolve_backend(path, language).update_symbol(path, name, new_code, scope)


@tool("Insert a new function/class after a named anchor symbol, into a class, or at end of file.",
      path=_PATH, code=P("string"), after=P("string", optional=True), scope=_SCOPE, language=_LANG)
@advised
def insert_symbol(path, code, after=None, scope=None, language=None):
    return _resolve_backend(path, language).insert_symbol(path, code, after, scope)


@tool("Add an import statement after the shebang, encoding cookie, module docstring, "
      "and any existing imports.",
      path=_PATH, statement=P("string"), language=_LANG)
@advised
def add_import(path, statement, language=None):
    return _resolve_backend(path, language).add_import(path, statement)


@tool("Remove an import (by module or imported name) from a file.",
      path=_PATH, name=P("string"), language=_LANG)
@advised
def remove_import(path, name, language=None):
    return _resolve_backend(path, language).remove_import(path, name)


def _python_files(skip=None):
    """Display paths of every .py file in the workdir, except `skip`."""
    skip_real = _full_path(skip) if skip else None   # "./a.py" and "a.py" are one file
    for real, shown in _walk_files(ws().workdir):
        if real.endswith(".py") and real != skip_real:
            yield shown


def _rename_elsewhere(path, old_name, new_name, kind, owner, limit=20):
    """Carry a rename into every other python file, where an import makes it
    certain what the name refers to. Returns lines for the tool's result."""
    from ..backends import _module_of
    backend = _resolve_backend(path)
    module = _module_of(ws().display(_full_path(path)))
    renamed, unsure = [], []
    for other in _python_files(skip=path):
        try:
            count, lines = backend.rename_in_importer(other, module, old_name, new_name,
                                                      owner if kind == "class" else None)
        except (SyntaxError, ValueError, OSError):
            continue
        if count:
            renamed.append(f"{other} ({count})")
        unsure += [f"{other}:{n}" for n in lines]
    out = []
    if renamed:
        out.append("Also renamed in: " + ", ".join(renamed))
    if unsure:
        if len(unsure) > limit:
            unsure = unsure[:limit] + [f"... and {len(unsure) - limit} more"]
        out.append(f"NOT renamed in other files, object type unknown, check by hand: .{old_name} at "
                   + ", ".join(unsure))
    return out


@tool("Rename an identifier, in this file and in every file that imports it. Token-aware: "
      "strings and comments are left alone. Without scope, a name defined more than once in "
      "the file is refused. With scope (a class) only that class's method is renamed. Uses "
      "the tool cannot be sure about (obj.method where obj's type is unknown) are listed, "
      "not changed.",
      path=_PATH, old_name=P("string"), new_name=P("string"), scope=_SCOPE, language=_LANG)
@advised
def rename_symbol(path, old_name, new_name, scope=None, language=None):
    backend = _resolve_backend(path, language)
    python = _is_python(path, language)
    # Asked before the rename: afterwards the definition has the new name.
    kind, owner = backend.owner_of(path, old_name, scope) if python else (None, None)
    result = backend.rename_symbol(path, old_name, new_name, scope)
    if result.startswith("OK") and kind and not path.startswith("@"):
        # A file that parses after a rename said OK while callers in other
        # files still used the old name. Where their import makes it certain
        # what they mean, Python fixes them; only the uncertain ones go back.
        result += "".join("\n" + line for line in
                          _rename_elsewhere(path, old_name, new_name, kind, owner))
    return result


@tool("Remove a function, class, or method by name.",
      path=_PATH, name=P("string"), scope=_SCOPE, language=_LANG)
@advised
def delete_symbol(path, name, scope=None, language=None):
    return _resolve_backend(path, language).delete_symbol(path, name, scope)


@tool("Find actual usages of a name (AST-aware), unlike search_files which matches "
      "any text, comments included. path may be a file, or a folder ('.' for the whole "
      "project). With scope, only that class's method or attribute. Run this before "
      "rename_symbol or delete_symbol on anything you did not just write yourself.",
      path=_PATH, name=P("string"), scope=_SCOPE, language=_LANG)
def find_references(path, name, scope=None, language=None):
    full = _full_path(path or ".")
    if not os.path.isdir(full):
        return _resolve_backend(path, language).find_references(path, name, scope)
    found = []
    for real, shown in _walk_files(full):
        if not real.endswith(".py"):
            continue
        try:
            result = _resolve_backend(shown).find_references(shown, name, scope)
        except SyntaxError as exc:
            found.append(f"{shown}: SKIPPED, does not parse (line {exc.lineno})")
            continue
        if not result.startswith("(no "):
            found.append(result)
    return "\n".join(found) if found else f"(no references to {name} found under {path})"


# Deliberately not @advised: a pure read whose success also starts with OK.
@tool("Parse a file and report syntax errors, if any. Run this after any edit.",
      path=_PATH, language=_LANG)
def check_syntax(path, language=None):
    return _resolve_backend(path, language).check_syntax(path)


# -- verification -----------------------------------------------------------
#
# Python reads the tool output and hands back one line per problem, so the
# model never has to dig a failure out of a page of console text. The checks
# that only read code run straight away; running the tests executes project
# code, so that one asks first, the same way run_command does.

VERIFY_CHECKS = ("syntax", "static", "types", "tests")
MAX_DIAGNOSTICS = 40


def _verify_syntax(files):
    out = []
    for real, shown in files:
        try:
            with open(real, "r", encoding="utf-8") as f:
                compile(f.read(), shown, "exec")
        except SyntaxError as exc:
            out.append(f"{shown}:{exc.lineno}: [syntax] {exc.msg}")
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            out.append(f"{shown}: [syntax] could not read: {exc}")
    return out


def _verify_static(files):
    try:
        from pyflakes.api import check as pyflakes_check
        from pyflakes.reporter import Reporter
    except ImportError:
        return ["[static] skipped: pyflakes is not installed (pip install pyflakes)"]
    import io
    out = []
    for real, shown in files:
        report = io.StringIO()
        try:
            with open(real, "r", encoding="utf-8") as f:
                pyflakes_check(f.read(), shown, Reporter(report, io.StringIO()))
        except (OSError, UnicodeDecodeError):
            continue
        for line in report.getvalue().splitlines():
            # "file:line:col: message" -> "file:line: [static] message"
            m = re.match(r"(.*?):(\d+):(?:\d+:)?\s*(.*)", line)
            out.append(f"{m.group(1)}:{m.group(2)}: [static] {m.group(3)}" if m else f"[static] {line}")
    return out


def _verify_types(files):
    try:
        from mypy import api as mypy_api
    except ImportError:
        return ["[types] skipped: mypy is not installed (pip install mypy)"]
    if not files:
        return []
    shown_for = {real: shown for real, shown in files}
    stdout, _, _ = mypy_api.run([real for real, _ in files] + [
        "--ignore-missing-imports", "--no-error-summary", "--hide-error-context",
        "--no-color-output", "--no-pretty", "--cache-dir", os.devnull])
    out = []
    for line in stdout.splitlines():
        m = re.match(r"(.*?):(\d+):(?:\d+:)?\s*error:\s*(.*)", line)
        if m:
            real = os.path.realpath(m.group(1))
            out.append(f"{shown_for.get(real, m.group(1))}:{m.group(2)}: [types] {m.group(3)}")
    return out


def _verify_tests(root):
    """Run the tests (after approval) and turn the output into one line per failure."""
    import importlib.util
    import sys
    if importlib.util.find_spec("pytest"):
        command = f'"{sys.executable}" -m pytest -q -rfE --tb=line -p no:cacheprovider'
    else:
        command = f'"{sys.executable}" -m unittest discover -q'
    approve = console.approve or _ask_at_terminal
    if not approve(command, root):
        return ["[tests] DECLINED: user did not approve running the tests"]
    try:
        result = subprocess.run(command, shell=True, cwd=root, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ["[tests] ERROR: tests timed out after 300s"]
    text = result.stdout + "\n" + result.stderr
    if result.returncode == 0:
        return []
    if "pytest" in command and result.returncode == 5:
        return ["[tests] no tests found"]
    out = []
    for line in text.splitlines():
        # pytest:   FAILED tests/test_a.py::test_x - AssertionError: ...
        # unittest: FAIL: test_x (test_a.TestA)
        m = re.match(r"(FAILED|ERROR)\s+(\S+?)(?:\s+-\s+(.*))?$", line) or \
            re.match(r"(FAIL|ERROR):\s+(.*)$", line)
        if m:
            out.append(f"[tests] {m.group(1)} {m.group(2)}" + (f": {m.group(3)}" if m.lastindex >= 3 and m.group(3) else ""))
    if not out:
        # Something failed that we could not parse (a collection error, a
        # crash). Better the tail of it than a bare "failed".
        tail = [l for l in text.splitlines() if l.strip()][-15:]
        out = [f"[tests] exit code {result.returncode}, output ends with:"] + ["  " + l for l in tail]
    return out


@tool("Check the project and get back one line per problem, not raw console output. "
      "checks: syntax (parses), static (pyflakes: undefined names, unused imports), types "
      "(mypy), tests (pytest or unittest; runs code, so it asks for approval first). "
      "Default: syntax and static. Run it after finishing a logical change, not only "
      "check_syntax after each edit.",
      path=_OPT_PATH,
      checks=P("array", "subset of: " + ", ".join(VERIFY_CHECKS), optional=True,
               items={"type": "string", "enum": list(VERIFY_CHECKS)}))
def verify_project(path=".", checks=None):
    root = _full_path(path or ".")
    if not os.path.exists(root):
        return f"ERROR: {path} does not exist"
    if isinstance(checks, str):   # small models often send "syntax,tests" instead of a list
        checks = [c.strip() for c in checks.split(",") if c.strip()]
    checks = list(checks or ["syntax", "static"])
    unknown = [c for c in checks if c not in VERIFY_CHECKS]
    if unknown:
        return f"ERROR: unknown check(s) {', '.join(unknown)}. Valid: {', '.join(VERIFY_CHECKS)}"
    if os.path.isfile(root):
        files = [(root, ws().display(root))] if root.endswith(".py") else []
        test_root = os.path.dirname(root)
    else:
        files = [(r, s) for r, s in _walk_files(root) if r.endswith(".py")]
        test_root = root

    problems, counts = [], {}
    for name in checks:
        found = {"syntax": lambda: _verify_syntax(files),
                 "static": lambda: _verify_static(files),
                 "types": lambda: _verify_types(files),
                 "tests": lambda: _verify_tests(test_root)}[name]()
        # A skipped or declined check is reported, but is not a problem in the code.
        real = [p for p in found if "skipped:" not in p and "DECLINED" not in p and "no tests found" not in p]
        counts[name] = len(real)
        problems += found

    total = sum(counts.values())
    summary = ", ".join(f"{k} {v}" for k, v in counts.items())
    head = (f"OK: no problems in {len(files)} file(s) ({summary})" if total == 0
            else f"FAIL: {total} problem(s) in {len(files)} file(s) ({summary})")
    if len(problems) > MAX_DIAGNOSTICS:
        problems = problems[:MAX_DIAGNOSTICS] + [f"... and {len(problems) - MAX_DIAGNOSTICS} more"]
    return "\n".join([head] + problems)


# -- project overview -------------------------------------------------------

def _module_name(shown):
    """'pkg/sub/mod.py' -> 'pkg.sub.mod', 'pkg/__init__.py' -> 'pkg'."""
    name = shown[:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name


@tool("A compact overview of the project, so you do not have to explore it file by "
      "file: entry points, tests, dependencies, which files import which, and each "
      "file's public classes and functions. Call it once at the start of a task.",
      path=_OPT_PATH)
def inspect_project(path="."):
    root = _full_path(path or ".")
    if not os.path.isdir(root):
        return f"ERROR: {path} is not a folder"
    files = sorted(((r, s) for r, s in _walk_files(root) if r.endswith(".py")), key=lambda x: x[1])
    if not files:
        return f"(no python files under {path})"

    modules = {_module_name(s): s for _, s in files}
    entry, tests, broken, total_lines = [], [], [], 0
    imports_of, public_of = {}, {}
    for real, shown in files:
        try:
            with open(real, "r", encoding="utf-8") as f:
                source = f.read()
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError):
            broken.append(shown)
            continue
        total_lines += source.count("\n") + 1
        base = os.path.basename(shown)
        if base.startswith("test_") or base.endswith("_test.py") or "/tests/" in f"/{shown}":
            tests.append(shown)
        uses = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and "__name__" in ast.dump(node.test) and "__main__" in ast.dump(node.test):
                entry.append(shown)
            if isinstance(node, ast.Import):
                uses.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                uses.add(node.module)
        # Only imports that land on a file of this project; the rest are libraries.
        imports_of[shown] = sorted(m for m in uses if m in modules or m.split(".")[0] in modules)
        names = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                methods = [c.name for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
                           and not c.name.startswith("_")]
                names.append(f"class {node.name}" + (f"({', '.join(methods[:8])}{', ...' if len(methods) > 8 else ''})"
                                                     if methods else ""))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                names.append(node.name)
        public_of[shown] = names

    out = [f"{len(files)} python file(s), about {total_lines} lines"]
    out.append("Entry points: " + (", ".join(sorted(set(entry))) or "(none found)"))
    out.append("Tests: " + (", ".join(tests) if tests else "(none found)"))
    for dep_file in ("requirements.txt", "pyproject.toml", "setup.py"):
        if os.path.isfile(os.path.join(root, dep_file)):
            if dep_file == "requirements.txt":
                with open(os.path.join(root, dep_file), "r", encoding="utf-8", errors="replace") as f:
                    deps = [l.strip() for l in f if l.strip() and not l.startswith("#")]
                out.append("Dependencies (requirements.txt): " + (", ".join(deps) or "(empty)"))
            else:
                out.append(f"Dependencies: see {dep_file}")
    if broken:
        out.append("Does not parse: " + ", ".join(broken))
    out.append("")
    out.append("Files (imports from this project -> public names):")
    for i, (_, shown) in enumerate(files):
        if i >= 60:
            out.append(f"... and {len(files) - 60} more files")
            break
        if shown in broken:
            continue
        line = f"  {shown}"
        if imports_of.get(shown):
            line += f"  [uses {', '.join(imports_of[shown])}]"
        names = public_of.get(shown) or []
        if names:
            line += ": " + "; ".join(names[:12]) + ("; ..." if len(names) > 12 else "")
        out.append(line)
    return "\n".join(out)


# -- the "list" meta-tool: five listings behind one enum ---------------------

def _need_path(target, path, fn, language):
    if not path:
        return f"ERROR: target '{target}' requires 'path'. Usage: list(target='{target}', path='file.py')"
    return fn(path, language)


LIST_TARGETS = {
    "symbols": lambda path, lang: _need_path("symbols", path, list_symbols, lang),
    "imports": lambda path, lang: _need_path("imports", path, list_imports, lang),
    "dir": lambda path, lang: list_dir(path or "."),
    "dependencies": lambda path, lang: list_dependencies(lang),
    "backups": lambda path, lang: list_backups(),
}


@tool("List something: symbols or imports of a file, files in a dir, declared "
      "dependencies, or backups. Supply path for symbols/imports/dir.",
      tool_name="list",
      target=P("string", enum=sorted(LIST_TARGETS)), path=_OPT_PATH, language=_LANG)
def list_things(target, path=None, language=None):
    fn = LIST_TARGETS.get(target)
    if fn is None:
        return f"ERROR: unknown list target '{target}'. Valid targets: {', '.join(sorted(LIST_TARGETS))}."
    return fn(path, language)

