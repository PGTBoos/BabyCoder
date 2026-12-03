"""
babycoder.backends

Language backends for the symbol tools. Only Python is real; C# and
TypeScript are registered stubs so the hook for Roslyn / the TS compiler API
is already in place. The file extension decides, with no python fallback.
"""

import ast
import io
import json
import keyword
import os
import re
import tokenize

from .core import _fuzzy_hint, _match_indent, _read_source, _soft_not_found, _write_source


def _span_start(node):
    """First line of a definition, decorators included. node.lineno is the
    'def' or 'class' line itself, so anything that cuts by lineno alone
    leaves @property and friends behind."""
    decorators = getattr(node, "decorator_list", None) or []
    return min([d.lineno for d in decorators] + [node.lineno])


def _char_col(line, byte_col):
    """AST col_offset counts utf-8 bytes; turn it into a str index."""
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))


def _module_of(path):
    """'pkg/sub/mod.py' -> 'pkg.sub.mod', 'pkg/__init__.py' -> 'pkg'."""
    name = path.replace("\\", "/")[:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name


def _resolve_from(here, node):
    """The absolute module a `from ... import` in module `here` reads from.
    Relative imports count dots up from here's package."""
    if not node.level:
        return node.module
    package = here.split(".")[:-1]   # the folder the importing file is in
    if node.level - 1 > len(package):
        return None
    base = package[:len(package) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else [])) or None


def _import_name_edits(lines, node, old_name):
    """Positions of old_name as an imported name in a from-import statement:
    after 'import', and not the alias after 'as'."""
    text = "".join(lines[node.lineno - 1:node.end_lineno])
    edits, after_import, previous = [], False, None
    try:
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type == tokenize.NAME:
                if t.string == "import":
                    after_import = True
                elif after_import and t.string == old_name and previous != "as":
                    i = node.lineno - 1 + t.start[0] - 1
                    edits.append((i, t.start[1], t.end[1]))
                previous = t.string
    except tokenize.TokenError:
        pass
    return edits


def _brings_decorators(code):
    """True if new code starts with a decorator, after any leading comments."""
    for line in code.splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            return text.startswith("@")
    return False


class LanguageBackend:
    """Interface every language backend must implement."""

    def list_symbols(self, path): raise NotImplementedError
    def read_symbol(self, path, name, scope=None): raise NotImplementedError
    def update_symbol(self, path, name, new_code, scope=None): raise NotImplementedError
    def insert_symbol(self, path, code, after=None, scope=None): raise NotImplementedError
    def list_imports(self, path): raise NotImplementedError
    def add_import(self, path, statement): raise NotImplementedError
    def remove_import(self, path, name): raise NotImplementedError
    def rename_symbol(self, path, old_name, new_name, scope=None): raise NotImplementedError
    def delete_symbol(self, path, name, scope=None): raise NotImplementedError
    def find_references(self, path, name, scope=None): raise NotImplementedError
    def check_syntax(self, path): raise NotImplementedError


class PythonBackend(LanguageBackend):
    """Real implementation on the standard library ast module."""

    def _find_node(self, tree, name, scope=None):
        # scope may be dotted, "Outer.Inner", to reach a nested class. Each
        # part has to be a class directly inside the one before it.
        body = tree.body
        for part in (scope.split(".") if scope else []):
            owner = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == part), None)
            if owner is None:
                return None
            body = owner.body
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return node
        return None

    def _symbol_names(self, tree) -> list:
        names = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
                if isinstance(node, ast.ClassDef):
                    names += [c.name for c in node.body
                              if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
        return names

    def _import_names(self, tree) -> list:
        names = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    names.append(node.module)
                names.extend(a.name for a in node.names)
        return names

    def _missing_symbol(self, tree, name, scope):
        subject = f"symbol{f' in scope {scope}' if scope else ''}"
        return _soft_not_found(subject, name, _fuzzy_hint(name, self._symbol_names(tree)))

    # -- read-only -----------------------------------------------------------

    def list_symbols(self, path):
        tree = ast.parse(_read_source(path))
        symbols = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append({"kind": "function", "name": node.name, "line": node.lineno})
            elif isinstance(node, ast.ClassDef):
                symbols.append({"kind": "class", "name": node.name, "line": node.lineno})
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append({"kind": "method", "name": child.name,
                                        "scope": node.name, "line": child.lineno})
        return json.dumps(symbols, indent=2)

    def read_symbol(self, path, name, scope=None):
        source = _read_source(path)
        tree = ast.parse(source)
        node = self._find_node(tree, name, scope)
        if node is None:
            return self._missing_symbol(tree, name, scope)
        # Show the decorators too. A model that never sees @property cannot
        # know it is there, and would not send it back on an update.
        decorators = "".join("@" + ast.get_source_segment(source, d) + "\n" for d in node.decorator_list)
        return decorators + ast.get_source_segment(source, node)

    def list_imports(self, path):
        tree = ast.parse(_read_source(path))
        imports = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.append("import " + ", ".join(a.name for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                imports.append(f"from {node.module} import " + ", ".join(a.name for a in node.names))
        return "\n".join(imports) if imports else "(no imports)"

    def check_syntax(self, path):
        try:
            ast.parse(_read_source(path))
        except SyntaxError as exc:
            return f"ERROR: syntax error at line {exc.lineno}, col {exc.offset}: {exc.msg}"
        return f"OK: {path} parses cleanly"

    # -- mutating ------------------------------------------------------------

    def update_symbol(self, path, name, new_code, scope=None):
        source = _read_source(path)
        tree = ast.parse(source)
        node = self._find_node(tree, name, scope)
        if node is None:
            return self._missing_symbol(tree, name, scope)
        new_code = _match_indent(new_code, " " * (node.col_offset or 0))
        lines = source.splitlines(keepends=True)

        # A leading comment in new_code is a fresh explanation of this symbol.
        # It sits outside the node's span, so without absorbing the existing
        # comment block above the def, each re-edit stacked another copy on
        # top of the last. Stops at the first blank or non-comment line.
        # Decorators sit above node.lineno. Replace them only when new_code
        # brings its own; otherwise keep the existing ones, so a bare def does
        # not silently drop @property, and a decorated one does not double it.
        start_line = node.lineno - 1
        if _brings_decorators(new_code):
            start_line = _span_start(node) - 1
        if new_code.lstrip().startswith("#"):
            while start_line > 0 and lines[start_line - 1].strip().startswith("#"):
                start_line -= 1

        new_source = "".join(lines[:start_line] + [new_code.rstrip("\n") + "\n"] + lines[node.end_lineno:])
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: edit would produce invalid syntax at line {exc.lineno}: {exc.msg}"
        _write_source(path, new_source)
        return f"OK: updated {name} in {path}"

    def insert_symbol(self, path, code, after=None, scope=None):
        source = _read_source(path)
        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)

        # Refuse to create a duplicate: across separate runs the model has no
        # memory of having inserted this already.
        inserted_name = None
        try:
            for node in ast.parse(code).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inserted_name = node.name
                    break
        except SyntaxError:
            pass  # the full-file parse below reports genuinely bad code
        if inserted_name:
            existing = self._find_node(tree, inserted_name, scope)
            if existing is not None:
                where = f" in scope {scope}" if scope else ""
                return (f"ERROR: '{inserted_name}' already exists{where} in {path} "
                        f"at line {existing.lineno}. Use update_symbol to replace it, "
                        f"or delete_symbol first if you intend to reinsert it.")

        indent = ""
        if after:
            node = self._find_node(tree, after, scope)
            if node is None:
                return _soft_not_found("anchor symbol", after, _fuzzy_hint(after, self._symbol_names(tree)))
            insert_at = node.end_lineno
            indent = " " * (node.col_offset or 0)
        elif scope:
            parent, _, last = scope.rpartition(".")
            node = self._find_node(tree, last, parent or None)
            if node is None:
                class_names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
                return _soft_not_found("scope", scope, _fuzzy_hint(scope, class_names))
            insert_at = node.end_lineno
            child_indent = next((c.col_offset for c in node.body if hasattr(c, "col_offset")), 4)
            indent = " " * child_indent
        else:
            insert_at = len(lines)

        code = _match_indent(code, indent)
        new_source = "".join(lines[:insert_at] + ["\n", code.rstrip("\n") + "\n"] + lines[insert_at:])
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: insert would produce invalid syntax at line {exc.lineno}: {exc.msg}"
        _write_source(path, new_source)
        anchor = after or (f"end of {scope}" if scope else "end of file")
        return f"OK: inserted new symbol after {anchor} in {path}"

    def add_import(self, path, statement):
        source = _read_source(path)
        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)

        normalized = statement.strip()
        if any(line.strip() == normalized for line in lines):
            return f"ERROR: import '{normalized}' is already present in {path}"

        insert_index = 0
        if lines and lines[0].startswith("#!"):
            insert_index = 1
        if len(lines) > insert_index and re.match(r"^#.*coding[:=]", lines[insert_index]):
            insert_index += 1
        body = tree.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            insert_index = max(insert_index, body[0].end_lineno)
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                insert_index = max(insert_index, node.end_lineno)

        new_source = "".join(lines[:insert_index] + [statement.rstrip("\n") + "\n"] + lines[insert_index:])
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: adding import would produce invalid syntax: {exc.msg}"
        _write_source(path, new_source)
        return f"OK: added '{statement}' to {path}"

    def remove_import(self, path, name):
        source = _read_source(path)
        tree = ast.parse(source)
        line_starts = [0]
        for line in source.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))

        def alias_text(alias):
            return f"{alias.name} as {alias.asname}" if alias.asname else alias.name

        # node -> replacement text, or None to delete the whole statement.
        # `import os, sys` naming "os" keeps "sys"; only naming the module of
        # a from-import removes the whole statement.
        replacements = {}
        for node in tree.body:
            if isinstance(node, ast.Import):
                if any(a.name == name for a in node.names):
                    kept = [a for a in node.names if a.name != name]
                    replacements[node] = "import " + ", ".join(alias_text(a) for a in kept) if kept else None
            elif isinstance(node, ast.ImportFrom):
                if node.module == name:
                    replacements[node] = None
                elif any(a.name == name for a in node.names):
                    kept = [a for a in node.names if a.name != name]
                    replacements[node] = (
                        f"from {'.' * node.level}{node.module or ''} import "
                        + ", ".join(alias_text(a) for a in kept)) if kept else None

        if not replacements:
            return _soft_not_found("import", name, _fuzzy_hint(name, self._import_names(tree)))

        # Bottom up, so offsets computed against the original stay valid.
        new_source = source
        for node in sorted(replacements, key=lambda n: n.lineno, reverse=True):
            start, end = line_starts[node.lineno - 1], line_starts[node.end_lineno]
            text = replacements[node]
            new_source = new_source[:start] + (text + "\n" if text is not None else "") + new_source[end:]
        _write_source(path, new_source)
        return f"OK: removed import {name} from {path}"

    def _definitions(self, tree, name):
        """Every def/class called `name`, at any depth, as (scope, lineno).
        scope is the dotted path of enclosing classes and functions, '' at
        module level."""
        found = []

        def walk(body, prefix):
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name == name:
                        found.append((prefix, node.lineno))
                    walk(node.body, f"{prefix}.{node.name}" if prefix else node.name)
                else:
                    # if/try/with blocks at module level can hold definitions too
                    for field in ("body", "orelse", "finalbody", "handlers"):
                        walk(getattr(node, field, None) or [], prefix)

        walk(tree.body, "")
        return found

    def _scoped_hits(self, tree, name, scope):
        """Usages of method/attribute `name` belonging to class `scope`.
        Returns (owner, sure, possible): sure are the definition, self./cls.
        inside the class, and ClassName.name anywhere; possible are other
        .name attributes, where Python cannot tell us the object's type."""
        parent, _, last = scope.rpartition(".")
        owner = self._find_node(tree, last, parent or None)
        if not isinstance(owner, ast.ClassDef):
            return None, [], []
        inside = {id(n) for n in ast.walk(owner)}
        sure, possible = [], []
        for child in owner.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name:
                sure.append(child)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Attribute) and node.attr == name):
                continue
            base = node.value.id if isinstance(node.value, ast.Name) else None
            if (id(node) in inside and base in ("self", "cls")) or base == last:
                sure.append(node)
            else:
                possible.append(node)
        return owner, sure, possible

    def _rename_scoped(self, path, source, tree, old_name, new_name, scope):
        owner, sure, possible = self._scoped_hits(tree, old_name, scope)
        if owner is None:
            class_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            return _soft_not_found("class", scope, _fuzzy_hint(scope.rpartition(".")[2], class_names))
        if not sure:
            return self._missing_symbol(tree, old_name, scope)

        lines = source.splitlines(keepends=True)
        edits = []   # (line index, start char, end char)
        for node in sure:
            if isinstance(node, ast.Attribute):
                # The attribute name ends where the node ends. AST columns are
                # utf-8 byte offsets, so convert before slicing the str.
                i = node.end_lineno - 1
                end = _char_col(lines[i], node.end_col_offset)
                start = end - len(old_name)
                if lines[i][start:end] == old_name:
                    edits.append((i, start, end))
            else:
                i = node.lineno - 1
                m = re.search(r"\b(?:def|class)\s+(" + re.escape(old_name) + r")\b", lines[i])
                if m:
                    edits.append((i, m.start(1), m.end(1)))

        for i, start, end in sorted(edits, reverse=True):
            lines[i] = lines[i][:start] + new_name + lines[i][end:]
        new_source = "".join(lines)
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: rename would produce invalid syntax: {exc.msg}"
        _write_source(path, new_source)

        result = f"OK: renamed {len(edits)} occurrence(s) of {scope}.{old_name} to {new_name} in {path}"
        if possible:
            shown = sorted({n.lineno for n in possible})
            result += (f"\nNOT renamed, object type unknown, check by hand: "
                       f".{old_name} at line(s) {', '.join(map(str, shown))}")
        return result

    def owner_of(self, path, name, scope=None):
        """Where a name to be renamed lives, for renaming it in other files.
        Returns ("module", None) for a module-level name, ("class", "A.B") for
        a method or nested class, or (None, None) for a name local to a
        function or defined more than once, which no other file can import."""
        if scope:
            return "class", scope
        try:
            tree = ast.parse(_read_source(path))
        except SyntaxError:
            return None, None
        defs = self._definitions(tree, name)
        if not defs:
            return "module", None   # a module-level variable, or nothing anyone imports
        if len(defs) > 1:
            return None, None
        if defs[0][0] == "":
            return "module", None
        if self._find_node(tree, name, defs[0][0]) is not None:
            return "class", defs[0][0]   # _find_node only walks classes, so this is a class path
        return None, None                 # inside a function: no other file can reach it

    def rename_in_importer(self, path, module, old_name, new_name, owner=None):
        """In another file, rename what is certain to be module.old_name (owner
        None) or module.Owner.old_name (owner a class path). Certain means the
        import says so: `from module import old_name`, `import module` then
        module.old_name, `from module import Owner` then Owner.old_name. An
        attribute on any other object is returned as unsure, not renamed.
        Returns (number renamed, unsure line numbers)."""
        source = _read_source(path)
        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)
        here = _module_of(path)
        owner_first, _, owner_rest = (owner or "").partition(".")

        direct = set()          # local names bound to module.old_name itself
        module_names = set()    # local names bound to the module, e.g. "m", "pkg.m"
        owner_names = set()     # local names bound to module.Owner
        import_edits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == module:
                        module_names.add(a.asname or a.name)
            elif isinstance(node, ast.ImportFrom):
                source_module = _resolve_from(here, node)
                for a in node.names:
                    if source_module == module:
                        if owner is None and a.name == old_name:
                            import_edits += _import_name_edits(lines, node, old_name)
                            if not a.asname:
                                direct.add(old_name)   # with "as h", the uses say h: leave them
                        elif owner and a.name == owner_first:
                            owner_names.add(a.asname or a.name)
                    elif source_module and f"{source_module}.{a.name}" == module:
                        module_names.add(a.asname or a.name)   # from pkg import m

        owner_paths = {n + (f".{owner_rest}" if owner_rest else "") for n in owner_names}
        if owner:
            owner_paths |= {f"{m}.{owner}" for m in module_names}

        edits, unsure = list(import_edits), set()
        for node in ast.walk(tree):
            if owner is None and isinstance(node, ast.Name) and node.id in direct:
                i = node.lineno - 1
                start = _char_col(lines[i], node.col_offset)
                edits.append((i, start, start + len(old_name)))
            elif isinstance(node, ast.Attribute) and node.attr == old_name:
                base = ast.unparse(node.value)
                certain = base in owner_paths if owner else base in module_names
                if certain:
                    i = node.end_lineno - 1
                    end = _char_col(lines[i], node.end_col_offset)
                    if lines[i][end - len(old_name):end] == old_name:
                        edits.append((i, end - len(old_name), end))
                elif owner:
                    unsure.add(node.lineno)   # obj.get_name: what obj is, we cannot know

        edits = sorted(set(edits), reverse=True)
        if edits:
            for i, start, end in edits:
                lines[i] = lines[i][:start] + new_name + lines[i][end:]
            new_source = "".join(lines)
            try:
                ast.parse(new_source)
            except SyntaxError:
                # Should not happen; if it does, touch nothing and let the
                # model see every line it would have changed.
                return 0, sorted(unsure | {e[0] + 1 for e in edits})
            _write_source(path, new_source)
        return len(edits), sorted(unsure)

    def rename_symbol(self, path, old_name, new_name, scope=None):
        if not new_name.isidentifier():
            return f"ERROR: {new_name!r} is not a valid Python identifier"
        source = _read_source(path)
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return f"ERROR: {path} does not parse (line {exc.lineno}: {exc.msg}); fix that before renaming"
        if scope:
            return self._rename_scoped(path, source, tree, old_name, new_name, scope)

        # Two definitions with the same name (Customer.get_name and
        # Supplier.get_name) cannot be told apart by spelling. Renaming every
        # token would rename both, so refuse and ask which one is meant.
        defs = self._definitions(tree, old_name)
        if len(defs) > 1:
            where = ", ".join(f"{s + '.' if s else ''}{old_name} (line {n})" for s, n in defs)
            return (f"ERROR: {old_name} is defined {len(defs)} times in {path}: {where}. "
                    f"Pass scope (the class name) to rename only one of them.")
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        except tokenize.TokenError as exc:
            return f"ERROR: could not tokenize {path}: {exc}"

        line_starts = [0]
        for line in source.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))

        edits = [(line_starts[t.start[0] - 1] + t.start[1], line_starts[t.end[0] - 1] + t.end[1])
                 for t in tokens if t.type == tokenize.NAME and t.string == old_name]
        if not edits:
            known = {t.string for t in tokens if t.type == tokenize.NAME and not keyword.iskeyword(t.string)}
            return _soft_not_found("name", old_name, _fuzzy_hint(old_name, known))

        new_source = source
        for start, end in reversed(edits):
            new_source = new_source[:start] + new_name + new_source[end:]
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: rename would produce invalid syntax: {exc.msg}"
        _write_source(path, new_source)
        return f"OK: renamed {len(edits)} occurrence(s) of {old_name} to {new_name} in {path}"

    def delete_symbol(self, path, name, scope=None):
        source = _read_source(path)
        tree = ast.parse(source)
        node = self._find_node(tree, name, scope)
        if node is None:
            return self._missing_symbol(tree, name, scope)
        lines = source.splitlines(keepends=True)
        # From the first decorator, or they are left behind and attach
        # themselves to whatever definition comes next. The comment block
        # directly above goes too: update_symbol treats it as part of the
        # symbol, so deleting must not leave it explaining nothing.
        start = _span_start(node) - 1
        while start > 0 and lines[start - 1].strip().startswith("#"):
            start -= 1
        new_source = "".join(lines[:start] + lines[node.end_lineno:])
        try:
            ast.parse(new_source)
        except SyntaxError as exc:
            return f"ERROR: delete would produce invalid syntax at line {exc.lineno}: {exc.msg}"
        _write_source(path, new_source)
        return f"OK: deleted {name} from {path}"

    def find_references(self, path, name, scope=None):
        source = _read_source(path)
        tree = ast.parse(source)
        lines = source.splitlines()

        def show(linenos):
            return [f"{path}:{n}: {lines[n - 1].strip() if 0 < n <= len(lines) else ''}"
                    for n in sorted(set(linenos))]

        if scope:
            owner, sure, possible = self._scoped_hits(tree, name, scope)
            if owner is None:
                return f"(no class {scope} in {path})"
            sure_lines = {n.lineno for n in sure}
            refs = show(sure_lines)
            maybe = show({n.lineno for n in possible} - sure_lines)
            if maybe:
                refs.append(f"Possibly {scope}.{name}, object type unknown:")
                refs += ["  " + r for r in maybe]
            return "\n".join(refs) if refs else f"(no references to {scope}.{name} found in {path})"

        # The def line itself counts: it is not an ast.Name, so it used to be
        # missing from the list.
        hits = []
        for node in ast.walk(tree):
            if ((isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name)
                    or (isinstance(node, ast.Name) and node.id == name)
                    or (isinstance(node, ast.Attribute) and node.attr == name)
                    or (isinstance(node, (ast.Import, ast.ImportFrom))
                        and any(name in (a.name, a.asname) or a.name.endswith("." + name)
                                for a in node.names))):
                hits.append(node.lineno)
        refs = show(hits)
        return "\n".join(refs) if refs else f"(no references to {name} found in {path})"


class NotImplementedBackend(LanguageBackend):
    """Placeholder so the dispatch table already lists every planned language."""

    def __init__(self, language_name):
        self.language_name = language_name

    def _not_ready(self, *args, **kwargs):
        return f"ERROR: {self.language_name} backend not implemented yet"

    list_symbols = read_symbol = update_symbol = insert_symbol = _not_ready
    list_imports = add_import = remove_import = rename_symbol = _not_ready
    delete_symbol = find_references = check_syntax = _not_ready


LANGUAGE_BACKENDS = {
    "python": PythonBackend(),
    "csharp": NotImplementedBackend("csharp"),
    "typescript": NotImplementedBackend("typescript"),
}

EXTENSION_TO_LANGUAGE = {".py": "python", ".cs": "csharp", ".ts": "typescript", ".tsx": "typescript"}


def _resolve_backend(path, language=None) -> LanguageBackend:
    # The file type decides. No python fallback for an unknown extension.
    if language is None:
        ext = os.path.splitext(path)[1].lower()
        language = EXTENSION_TO_LANGUAGE.get(ext)
        if language is None:
            return NotImplementedBackend(f"unknown extension {ext!r}")
    return LANGUAGE_BACKENDS.get(language) or NotImplementedBackend(language)


def _is_python(path, language=None) -> bool:
    return (language or EXTENSION_TO_LANGUAGE.get(os.path.splitext(path)[1].lower())) == "python"

