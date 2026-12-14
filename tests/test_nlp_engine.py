import unittest
from pathlib import Path

from whatsapp_nlp.nlp_engine import analyze_chat, render_html_report, search_messages
from whatsapp_nlp.parser import parse_whatsapp_chat

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestNLPEngine(unittest.TestCase):
    def test_full_nlp_pipeline_on_sample(self):
        raw = (SAMPLE_DIR / "college_tech_group.txt").read_text(encoding="utf-8")
        parsed = parse_whatsapp_chat(raw)
        result = analyze_chat(parsed)

        ov = result["overview"]
        self.assertEqual(ov["total_messages"], len(parsed.messages))
        self.assertEqual(ov["active_members"], 7)
        self.assertGreater(ov["total_words"], 200)
        self.assertGreaterEqual(ov["avg_sentiment"], -1.0)
        self.assertLessEqual(ov["avg_sentiment"], 1.0)
        self.assertGreaterEqual(len(result["insights"]), 3)
        self.assertGreaterEqual(len(result["topics"]), 2)
        self.assertGreater(len(result["wordcloud"]), 10)
        self.assertEqual(len(result["members"]), 7)
        self.assertEqual(len(result["network"]["nodes"]), 7)
        self.assertGreater(len(result["network"]["edges"]), 0)
        self.assertEqual(len(result["heatmap"]), 7)
        self.assertEqual(len(result["heatmap"][0]), 24)

        report_html = render_html_report(result, "Test Group")
        self.assertIn("Test Group", report_html)
        self.assertIn("Discovered Topics", report_html)

    def test_negation_and_search(self):
        raw = (
            "01/11/2026, 9:00 am - Alice: This parser is not bad at all, actually really good!\n"
            "01/11/2026, 9:02 am - Bob: The database migration failed with an error 😡\n"
            "01/11/2026, 9:05 am - Alice: Let's celebrate the launch 🎉🚀\n"
        )
        parsed = parse_whatsapp_chat(raw)
        result = analyze_chat(parsed)

        self.assertGreater(result["messages"][0]["sentiment"], 0)
        self.assertLess(result["messages"][1]["sentiment"], 0)
        self.assertEqual(result["messages"][1]["emotion"], "Frustration")

        hits = search_messages(result, query="database error")
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["sender"], "Bob")
