from __future__ import annotations

import unittest

from _helpers import ROOT, SERVER_DIR  # noqa: F401  (sys.path bootstrap)

from npu_rag_mcp.chunker import Chunk, chunk_text, extract_terms, language_for, normalize_text


class NormalizeTests(unittest.TestCase):
    def test_camel_case_split(self) -> None:
        out = normalize_text("getValue loadModelConfig HTTPResponse")
        self.assertIn("get Value", out)
        self.assertIn("load Model Config", out)
        self.assertIn("HTTP Response", out)

    def test_extract_terms(self) -> None:
        terms = extract_terms("How to loadModel with get_value? load_value registry")
        self.assertEqual(
            terms,
            ["how", "to", "load", "model", "with", "get", "value", "registry"],
        )

    def test_extract_terms_dedupes(self) -> None:
        self.assertEqual(extract_terms("kernel kernel KERNEL kernel"), ["kernel"])

    def test_language_for(self) -> None:
        self.assertEqual(language_for("src/x.cpp"), "cpp")
        self.assertEqual(language_for("README.md"), "markdown")
        self.assertEqual(language_for("Dockerfile"), "dockerfile")
        self.assertEqual(language_for("Makefile"), "makefile")
        self.assertEqual(language_for("weird.unknownext"), "text")


class ChunkTextTests(unittest.TestCase):
    def test_empty_and_blank(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("\n\n  \n"), [])

    def test_short_text_single_chunk(self) -> None:
        chunks = chunk_text("line1\nline2\nline3", "text")
        self.assertEqual(len(chunks), 1)
        c = chunks[0]
        self.assertEqual((c.start_line, c.end_line), (1, 3))
        self.assertEqual(c.content, "line1\nline2\nline3")

    def test_windows_crlf(self) -> None:
        chunks = chunk_text("a\r\nb\r\nc\r\n", "text")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content.splitlines(), ["a", "b", "c"])

    def test_long_text_overlap_and_coverage(self) -> None:
        lines = [f"line {i}" for i in range(1, 501)]
        chunks = chunk_text("\n".join(lines), "text", max_lines=80, overlap=15)
        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[-1].end_line, 500)
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertEqual(prev.end_line - nxt.start_line + 1, 15 + 1 - 1)  # 15 shared lines
            self.assertLess(prev.start_line, nxt.start_line)
        for c in chunks:
            self.assertLessEqual(c.end_line - c.start_line + 1, 80)
            self.assertEqual(len(c.content.splitlines()), c.end_line - c.start_line + 1)
        # Coverage: no gaps.
        covered = set()
        for c in chunks:
            covered.update(range(c.start_line, c.end_line + 1))
        self.assertEqual(covered, set(range(1, 501)))

    def test_smart_break_on_blank_or_symbol(self) -> None:
        body = []
        for fn in range(6):
            body.append(f"def func_{fn}(x):")
            for i in range(12):
                body.append(f"    v{i} = x + {i}")
            body.append("")
        chunks = chunk_text("\n".join(body), "python", max_lines=30, overlap=5)
        # The first chunk starts at a function boundary, so it ends right before the blank line
        # that precedes the next function (i.e. after the complete body of function #2).
        self.assertEqual(chunks[0].end_line, 28)  # ends at the def boundary (+ trailing blank line)
        self.assertEqual(chunks[0].content.splitlines()[-1], "    v11 = x + 11")
        # Every chunk respects the window and the last one reaches the end of the text.
        for c in chunks:
            self.assertLessEqual(c.end_line - c.start_line + 1, 30)
        self.assertGreaterEqual(chunks[-1].end_line, len(body) - 1)  # trailing blank line may be omitted

    def test_symbol_assigned(self) -> None:
        text = "\n".join(
            [
                "import os",
                "",
                "class ModelLoader:",
                "    def load(self, path):",
                "        return path",
                "",
                "def compute_budget(x):",
                "    return x * 2",
            ]
            + [f"# trailing comment {i}" for i in range(100)]
        )
        chunks = chunk_text(text, "python", max_lines=40, overlap=5)
        self.assertTrue(any(c.symbol == "compute_budget" for c in chunks))
        # The first chunk has no definition before its start, so it lists the
        # top-level symbols that start inside it.
        self.assertEqual(chunks[0].symbol, "ModelLoader | compute_budget")

    def test_chunk_symbol_lists_multiple_top_level_symbols(self) -> None:
        text = "\n".join(
            [
                "import os",
                "",
                "def foo():",
                "    return 1",
                "",
                "def bar():",
                "    return 2",
                "",
                "class Baz:",
                "    def method(self):",
                "        return 3",
            ]
        )
        chunks = chunk_text(text, "python", max_lines=40, overlap=5)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].symbol, "foo | bar | Baz")

    def test_markdown_heading_symbol(self) -> None:
        text = "# Title\nintro\n\n## Section A\ntext\n"
        chunks = chunk_text(text, "markdown")
        self.assertEqual(chunks[0].symbol, "Title")

    def test_python_long_method_keeps_full_symbol_chain(self) -> None:
        body = ["class Service:", "    def handle(self, x):"]
        for i in range(120):
            body.append(f"        v{i} = x + {i}")
            if i % 15 == 14:
                body.append("")
        chunks = chunk_text("\n".join(body), "python", max_lines=30, overlap=5)
        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0].symbol, "Service")
        for c in chunks[1:]:
            self.assertEqual(c.symbol, "Service.handle")

    def test_python_multiline_signature_and_nested_function_chain(self) -> None:
        lines = [
            "class Outer:",
            "    class Inner:",
            "        def method(",
            "            self,",
            "            value,",
            "        ):",
            "            def helper():",
        ]
        lines += [f"                v{i} = value + {i}" for i in range(70)]
        chunks = chunk_text("\n".join(lines), "python", max_lines=30, overlap=5)
        self.assertTrue(any(c.symbol == "Outer.Inner.method.helper" for c in chunks))

    def test_python_docstring_does_not_break_symbol_chain(self) -> None:
        lines = [
            "class Service:",
            '    """Class docs with ( an unmatched paren."""',
            "    def first(self):",
            '        """',
            "        Docstring mentions foo(",
            '        """',
        ]
        lines += [f"        v{i} = {i}" for i in range(40)]
        lines += ["", "    def second(self):"]
        lines += [f"        w{i} = {i}" for i in range(40)]
        chunks = chunk_text("\n".join(lines), "python", max_lines=25, overlap=5)
        self.assertTrue(any(c.symbol == "Service.first" for c in chunks))
        self.assertTrue(any(c.symbol == "Service.second" for c in chunks))
        self.assertTrue(all("first.second" not in c.symbol for c in chunks))

    def test_cpp_namespace_class_method_chain(self) -> None:
        lines = [
            "namespace ns {",
            "class Loader {",
            "public:",
            "    int load(int x) {",
        ]
        lines += [f"        int v{i} = x + {i};" for i in range(70)]
        lines += ["        return 0;", "    }", "};", "}"]
        chunks = chunk_text("\n".join(lines), "cpp", max_lines=30, overlap=5)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(c.symbol == "ns::Loader::load" for c in chunks))

    def test_cpp_allman_braces_keep_method_chain(self) -> None:
        lines = [
            "class Loader",
            "{",
            "public:",
            "    void load()",
            "    {",
        ]
        lines += [f"        int v{i} = {i};" for i in range(60)]
        lines += ["    }", "};"]
        chunks = chunk_text("\n".join(lines), "cpp", max_lines=30, overlap=5)
        self.assertTrue(any(c.symbol == "Loader::load" for c in chunks))

    def test_cpp_calls_and_initializers_are_not_symbols(self) -> None:
        lines = [
            "class Loader {",
            "public:",
            "    void run() {",
            "        auto x = foo(a, b);",
            "        const auto ptr = std::make_shared<Foo>(",
            "            arg1,",
            "            arg2",
            "        );",
            "        std::cout << foo(a);",
            "        x = bar(",
            "            a",
            "        );",
            "        obj->run();",
            "        this->run();",
            "        foo.bar();",
        ]
        lines += [f"        int v{i} = {i};" for i in range(50)]
        lines += ["        return compute_value();", "    }", "};"]
        chunks = chunk_text("\n".join(lines), "cpp", max_lines=25, overlap=5)
        self.assertEqual(chunks[0].symbol, "Loader")
        for c in chunks[1:]:
            self.assertEqual(c.symbol, "Loader::run")

    def test_cpp_multiline_call_keeps_enclosing_symbol(self) -> None:
        lines = [
            "void run() {",
            "    auto res = compute_value(",
            "        first_arg,",
            "        second_arg",
            "    );",
        ]
        lines += [f"    int v{i} = {i};" for i in range(40)]
        lines += ["}"]
        chunks = chunk_text("\n".join(lines), "cpp", max_lines=20, overlap=5)
        self.assertTrue(any(c.symbol == "run" for c in chunks))
        self.assertTrue(all("compute_value" not in c.symbol for c in chunks))

    def test_cpp_operator_overloads_are_symbols(self) -> None:
        lines = ["class Foo {", "public:"]
        for op in ("operator==", "operator=", "operator<<"):
            lines.append(f"    bool {op}(const Foo& other) const {{")
            lines += [f"        int v{i} = {i};" for i in range(10)]
            lines.append("    }")
        lines.append("};")
        chunks = chunk_text(
            "\n".join(lines), "cpp", max_lines=20, overlap=5, min_lines=5
        )
        symbols = [c.symbol for c in chunks]
        for op in ("Foo::operator==", "Foo::operator=", "Foo::operator<<"):
            self.assertTrue(any(op in s for s in symbols), (op, symbols))

    def test_js_calls_and_initializers_are_not_symbols(self) -> None:
        lines = [
            "export class Loader {",
            "  async load(path) {",
            "    x = fetch(path);",
            "    x = await fetch(",
            "      path,",
            "    );",
            "    this.load(path);",
            "    foo.bar(path);",
            "    obj?.run(path);",
        ]
        lines += [f"    const v{i} = compute({i});" for i in range(40)]
        lines += ["  }", "}"]
        chunks = chunk_text("\n".join(lines), "javascript", max_lines=20, overlap=5)
        # Local const initializers are not mistaken for methods of Loader.load.
        self.assertTrue(all("fetch" not in c.symbol for c in chunks))
        self.assertTrue(all("bar" not in c.symbol for c in chunks))
        self.assertTrue(any(c.symbol == "Loader.load" for c in chunks))

    def test_rust_impl_chain_ignores_local_let_bindings(self) -> None:
        lines = [
            "impl<'a, T: Copy> Loader<'a, T> {",
            "    pub fn run(&self) -> i32 {",
        ]
        lines += [f"        let v{i} = {i};" for i in range(60)]
        lines += ["        v0", "    }", "}"]
        chunks = chunk_text("\n".join(lines), "rust", max_lines=30, overlap=5)
        self.assertTrue(any(c.symbol == "Loader::run" for c in chunks))
        self.assertTrue(all("let " not in c.symbol for c in chunks))

    def test_markdown_nested_heading_chain(self) -> None:
        lines = ["# Title"]
        lines += [f"intro line {i}" for i in range(60)]
        lines += ["## Section A"]
        lines += [f"section line {i}" for i in range(40)]
        chunks = chunk_text("\n".join(lines), "markdown", max_lines=30, overlap=5)
        self.assertTrue(any(c.symbol == "Title > Section A" for c in chunks))

    def test_closing_block_boundary_ends_chunk(self) -> None:
        lines = [
            "void a() {",
            "    int x = 1;",
            "    int y = 2;",
            "    int z = 3;",
            "}",
            "// c1",
            "// c2",
            "// c3",
            "// c4",
            "void b() {",
            "}",
        ]
        chunks = chunk_text(
            "\n".join(lines), "cpp", max_lines=6, overlap=1, min_lines=2
        )
        self.assertEqual(chunks[0].end_line, 5)

    def test_tiny_tail_merged(self) -> None:
        lines = [f"l{i}" for i in range(1, 86)]  # 80 + 5 tail
        chunks = chunk_text("\n".join(lines), "text", max_lines=80, overlap=15)
        self.assertEqual(chunks[-1].end_line, 85)
        self.assertLessEqual(len(chunks), 2)


if __name__ == "__main__":
    unittest.main()
