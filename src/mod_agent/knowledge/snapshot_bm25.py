"""Lexical fallback over the already authorized, immutable source snapshot."""
from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from src.mod_agent.knowledge.bm25_indexer import bm25_term_score, tokenize_bm25
from src.mod_agent.knowledge.indexer import IncrementalIndexer


class SnapshotBM25:
    """Use the source indexer's chunking, tokenizer and scoring without opening live files."""

    def __init__(self, files):
        self.chunks = []
        self.document_frequencies = Counter()
        total_length = 0
        for path, content in sorted(files.items()):
            for text, span in IncrementalIndexer._bounded_chunks(path=Path(path), text=content):
                counts = Counter(tokenize_bm25(text))
                length = sum(counts.values())
                total_length += length
                self.document_frequencies.update(counts.keys())
                self.chunks.append((path, span.start_line, text, counts, length))
        self.mean_length = total_length / len(self.chunks) if self.chunks else 0

    def matching_lines(self, terms):
        if not self.mean_length:
            return []
        ranked = []
        for path, start_line, text, counts, length in self.chunks:
            present = [term for term in terms if term in counts]
            if not present:
                continue
            score = sum(bm25_term_score(counts[t], self.document_frequencies[t],
                                        len(self.chunks), length, self.mean_length) for t in present)
            # Anchor the suggested read on a line that actually contains a matching token.
            best_count = 0
            for index, line in enumerate(text.splitlines()):
                matching = [term for term in present if term in line.casefold()]
                if len(matching) > best_count:
                    anchor = (path, start_line + index, matching[0])
                    best_count = len(matching)
            if best_count:
                ranked.append((-score, *anchor))
        seen = set()
        rows = []
        for _, path, number, term in sorted(ranked):
            if (path, number) not in seen:
                seen.add((path, number))
                rows.append((path, number, term))
        return rows


def multiword_terms(query):
    if len(query.split()) < 2:
        return ()
    terms = tuple(dict.fromkeys(tokenize_bm25(query)))
    return terms if len(terms) > 1 else ()


def is_test_module(path: str) -> bool:
    file = PurePosixPath(path)
    return (file.suffix == ".py" and file.name not in {"conftest.py", "__init__.py"}
            and (file.name.startswith("test_") or file.name.endswith("_test.py")
                 or file.name == "tests.py" or bool({"test", "tests", "testing"} & set(file.parts[:-1]))))


def _terms(text):
    yield from re.findall(r"\b[a-z_]\w*(?:\.[a-z_]\w*)+\b", text.casefold())
    for word in re.findall(r"(?:--)?[a-zA-Z_]\w*", text.casefold()):
        if len(word) > 2:
            yield word
        if "_" in word:
            yield from (part for part in word.split("_") if len(part) > 2)


def related_tests(files, issue, limit=5):
    """Rank actual test functions in the permitted snapshot, with executable read coordinates."""
    documents, hosts, frequencies = [], {}, Counter()
    for path, source in sorted(files.items()):
        if not is_test_module(path) and PurePosixPath(path).name != "conftest.py":
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, RecursionError, ValueError):
            continue
        lines = source.splitlines()
        scopes = [(None, node) for node in tree.body]
        scopes.extend((cls.name, item) for cls in tree.body if isinstance(cls, ast.ClassDef)
                      for item in cls.body)
        for owner, node in scopes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                callee = decorator.func if isinstance(decorator, ast.Call) else decorator
                if ast.unparse(callee).rsplit(".", 1)[-1] == "fixture":
                    name = node.name
                    if isinstance(decorator, ast.Call):
                        name = next((k.value.value for k in decorator.keywords
                                     if k.arg == "name" and isinstance(k.value, ast.Constant)), name)
                    hosts[path, owner, name] = node.lineno
            if not node.name.startswith("test") or not is_test_module(path):
                continue
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            body = "\n".join(lines[first - 1:node.end_lineno])
            counts = Counter(_terms(body))
            counts.update(_terms(node.name))
            frequencies.update(counts.keys())
            params = [arg.arg for arg in node.args.args if arg.arg not in ("self", "cls")]
            documents.append((path, first, node.end_lineno, node.name, counts, params, owner))
    if not documents:
        return []
    # 为什么要有它：按同一测试中的真实符号和命令行选项排序，不能把已登记的回归测试当作目标用例。
    query = set(_terms(issue))
    title = set(_terms(issue.splitlines()[0])) if issue else set()
    mean = sum(sum(row[4].values()) for row in documents) / len(documents)
    ranked = []
    for path, first, last, name, counts, params, owner in documents:
        matched = sorted(query.intersection(counts))
        if not matched:
            continue
        length = sum(counts.values())
        score = sum(bm25_term_score(counts[t], frequencies[t], len(documents), length, mean)
                    * (4 if "." in t or "_" in t or t.startswith("--") else 1)
                    * (2 if t in title else 1) for t in matched)
        # 为什么要有它：同名夹具只在所属类、当前文件和上层 conftest 中解析，不能指向兄弟类。
        visible = [(path, owner), (path, None)]
        visible.extend((str(p / "conftest.py"), None) for p in PurePosixPath(path).parents)
        fixtures = []
        for arg in params[:5]:
            found = next(({"path": p, "line": hosts[p, cls, arg]} for p, cls in visible
                          if (p, cls, arg) in hosts), {})
            fixtures.append({"name": arg, **found})
        ranked.append((score, {"path": path, "line": first, "lines": min(40, last - first + 1),
                               "name": name, "fixtures": fixtures, **({"class": owner} if owner else {})}))
    return [row for _, row in sorted(ranked, key=lambda item: -item[0])[:limit]]
