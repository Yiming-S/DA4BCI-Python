"""Build the website with: python -m sphinx -W -b html docs docs/_build/html"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE / "_ext"), str(HERE / "_examples")]

import da4bci  # noqa: E402

project = "DA4BCI"
author = "Yiming Shen and David Degras"
copyright = "2026, " + author
version = release = da4bci.__version__

extensions = ["example", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
exclude_patterns = ["_build", "*.md"]
templates_path = ["_templates"]
nitpicky = False

autodoc_member_order = "bysource"
napoleon_google_docstring = False
napoleon_use_rtype = False
python_display_short_literal_types = True
add_module_names = False

html_theme = "basic"
html_title = "DA4BCI"
html_baseurl = "https://yiming-s.github.io/DA4BCI-Python/"
html_static_path = ["_static"]
# Google Search Console reads this file to confirm who owns the site. It has to stay.
html_extra_path = ["google912734543313c333.html"]
html_css_files = ["style.css"]
html_js_files = [("site.js", {"defer": "defer"})]
html_copy_source = False
html_show_sourcelink = False
html_use_index = False
html_domain_indices = False
html_show_sphinx = False
pygments_style = "friendly"
html_context = {
    "repository": "https://github.com/Yiming-S/DA4BCI-Python",
    "structured_data": json.dumps({
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "DA4BCI",
        "description": "Python package with eleven domain adaptation methods for EEG features in brain-computer interfaces.",
        "url": html_baseurl,
        "codeRepository": "https://github.com/Yiming-S/DA4BCI-Python",
        "programmingLanguage": "Python",
        "version": release,
        "license": "https://opensource.org/license/mit",
        "sameAs": ["https://pypi.org/project/da4bci/", "https://doi.org/10.5281/zenodo.25343489"],
        "author": [
            {"@type": "Person", "name": "Yiming Shen", "sameAs": "https://orcid.org/0009-0004-6282-3755"},
            {"@type": "Person", "name": "David Degras", "sameAs": "https://orcid.org/0000-0002-7221-584X"},
        ],
    }, indent=1),
}


def write_sitemap(app, error):
    """List every page except the search page for search engines."""
    if error or app.builder.name != "html":
        return
    pages = sorted(app.env.found_docs)
    urls = "".join(f"<url><loc>{html_baseurl}{'' if p == 'index' else p + '.html'}</loc></url>\n" for p in pages)
    (Path(app.outdir) / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n', encoding="utf-8")
    # GitHub Pages leaves out folders that start with an underscore without this file.
    (Path(app.outdir) / ".nojekyll").touch()


def description(app, pagename, templatename, context, doctree):
    """Give the template the description of the page and its canonical address."""
    found = re.search(r'<meta content="([^"]*)" name="description"', context.get("metatags", ""))
    context["description"] = found.group(1) if found else ""
    if pagename == "index":
        context["pageurl"] = html_baseurl


def setup(app):
    # The citation names the version twice in code that Sphinx cannot fill in.
    if (HERE / "cite.rst").read_text(encoding="utf-8").count(release) < 2:
        raise RuntimeError(f"Update the version in cite.rst to {release}.")
    app.connect("build-finished", write_sitemap)
    app.connect("html-page-context", description)
