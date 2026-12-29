"""Run the code of an example during the build and show its output and figure.

    .. example::
       :data: two_sessions
       :plot: Text that describes the figure

       fit = domain_adaptation(source, target, method="coral")

``data`` puts a file from ``_examples`` in front of the code, so that readers can
copy a complete script. ``continue`` keeps the variables of the previous example
on the page. ``hidden`` shows the prepended file in a closed box. ``plot`` draws
the function named in ``figure`` from ``_examples/figures.py``.
"""

import contextlib
import hashlib
import io
from html import escape
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective


class Example(SphinxDirective):
    has_content = True
    option_spec = {
        "data": directives.unchanged_required,
        "hidden": directives.unchanged_required,
        "continue": directives.flag,
        "plot": directives.unchanged_required,
        "figure": directives.unchanged_required,
        "caption": directives.unchanged_required,
    }

    def run(self):
        folder = Path(self.env.srcdir) / "_examples"
        code, setup = "\n".join(self.content), ""
        for name in ("data", "hidden"):
            if name in self.options:
                file = folder / (self.options[name] + ".py")
                self.env.note_dependency(str(file))
                setup = file.read_text(encoding="utf-8").rstrip()
        self.env.note_dependency(str(folder / "figures.py"))

        spaces = self.env.temp_data
        if "continue" not in self.options:
            spaces["example"] = {"__name__": "example"}
        space, printed = spaces["example"], io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(setup + "\n\n" + code, self.get_location(), "exec"), space)
        except Exception as error:
            raise self.error(f"The example failed: {error!r}") from error

        result = []
        if "hidden" in self.options:
            result.append(nodes.raw("", '<details class="setup"><summary>Simulated recordings used below</summary>', format="html"))
            result.append(self.code(setup))
            result.append(nodes.raw("", "</details>", format="html"))
            result.append(self.code(code))
        else:
            result.append(self.code(f"{setup}\n\n{code}" if setup else code))
        text = printed.getvalue().rstrip()
        if text:
            output = nodes.literal_block(text, text, language="text")
            result.append(nodes.container("", output, classes=["output"]))
        if "plot" in self.options:
            result.append(self.draw(space))
        return result

    def code(self, text):
        block = nodes.literal_block(text, text, language="python")
        self.set_source_info(block)
        return block

    def draw(self, space):
        import figures

        svg = figures.svg(getattr(figures, self.options.get("figure", "before_after")), space)
        key = hashlib.sha256(svg).hexdigest()[:8]
        name = f"{self.env.docname.replace('/', '-')}-{key}.svg"
        folder = Path(self.env.app.outdir) / "_images"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(svg)
        up = "../" * self.env.docname.count("/")
        width, height = figures.size(svg)
        caption = self.options.get("caption", "")
        html = (f'<figure><img src="{up}_images/{name}" width="{width}" height="{height}" '
                f'alt="{plain(self.options["plot"])}">'
                + (f"<figcaption>{plain(caption)}</figcaption>" if caption else "") + "</figure>")
        return nodes.raw("", html, format="html")


def plain(text):
    return escape(" ".join(text.split()), quote=True)


def setup(app):
    app.add_directive("example", Example)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
