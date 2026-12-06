"""Check safe rendering, source freshness and repository link resolution."""

import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

from competition.writeup.build import DEFAULT_REPOSITORY_URL, build_page


class Page(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.tags, self.hrefs, self.ids = [], [], []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        attributes = dict(attrs)
        if "href" in attributes:
            self.hrefs.append(attributes["href"])
        if "id" in attributes:
            self.ids.append(attributes["id"])


class WriteupBuildTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "competition").mkdir()
        (self.root / "human-docs").mkdir()
        (self.root / "human-docs/guide.md").write_text("# Guide\n")
        self.source = self.root / "competition/WRITEUP.md"

    def test_render_is_safe_and_relative_links_use_the_selected_code_repository(self):
        self.source.write_text(
            "# Source title\n\n## Method\n\n[Guide](../human-docs/guide.md#guide) and [method](#method).\n\n![Figure](https://example.com/figure.png)\n\n<script>alert(1)</script>\n\n```html\n<script>example</script>\n```\n"
        )
        document = build_page(self.source, root=self.root)
        page = Page(document)
        self.assertEqual(1, page.tags.count("h1"))
        self.assertNotIn("script", page.tags)
        self.assertNotIn("img", page.tags)
        self.assertIn(DEFAULT_REPOSITORY_URL + "/human-docs/guide.md#guide", page.hrefs)
        self.assertIn("method", page.ids)
        public = build_page(self.source, "https://github.com/Dljdd/halo/blob/work", self.root)
        self.assertNotIn("halo-private", public)

    def test_build_is_deterministic_and_changes_when_the_source_changes(self):
        self.source.write_text("# Writeup\n\n## Results\n\nSource statement.\n")
        first = build_page(self.source, root=self.root)
        self.assertEqual(first, build_page(self.source, root=self.root))
        self.source.write_text(self.source.read_text().replace("Source statement.", "Updated source statement."))
        self.assertNotEqual(first, build_page(self.source, root=self.root))

    def test_release_uses_public_links_and_research_label(self):
        self.source.write_text("# Writeup\n\n[Guide](../human-docs/guide.md)\n")
        with self.assertRaises(ValueError):
            build_page(self.source, root=self.root, release=True)
        release = build_page(self.source, "https://github.com/Dljdd/halo/blob/work", self.root, release=True)
        self.assertIn("Research prototype", release)
        self.assertIn("source-sha256", release)
        self.assertNotIn("halo-private", release)
        self.assertNotIn("Draft preview", release)
        self.assertNotIn("noindex", release)

    def test_missing_file_links_and_invalid_local_anchors_fail(self):
        for link in ("../missing.md", "../../outside.md", "#missing"):
            self.source.write_text(f"# Writeup\n\n[Link]({link})\n")
            with self.subTest(link=link), self.assertRaises(ValueError):
                build_page(self.source, root=self.root)


if __name__ == "__main__":
    unittest.main()
