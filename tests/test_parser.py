import io
import unittest
import zipfile
from pathlib import Path

from whatsapp_nlp.parser import parse_whatsapp_bytes, parse_whatsapp_chat

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestParser(unittest.TestCase):
    def test_parse_android_sample(self):
        raw = (SAMPLE_DIR / "college_tech_group.txt").read_text(encoding="utf-8")
        parsed = parse_whatsapp_chat(raw)
        self.assertEqual(parsed.format_detected, "android")
        self.assertEqual(len(parsed.participants), 7)
        self.assertGreater(len(parsed.messages), 40)
        self.assertTrue(any(m.is_media for m in parsed.messages))
        self.assertTrue(any(m.is_deleted for m in parsed.messages))
        self.assertTrue(any(m.urls for m in parsed.messages))
        self.assertGreaterEqual(len(parsed.system_messages), 2)

    def test_parse_ios_sample(self):
        raw = (SAMPLE_DIR / "startup_team_chat.txt").read_text(encoding="utf-8")
        parsed = parse_whatsapp_chat(raw)
        self.assertEqual(parsed.format_detected, "ios")
        self.assertEqual(len(parsed.participants), 6)
        self.assertTrue(any(m.is_media for m in parsed.messages))
        self.assertGreaterEqual(len(parsed.system_messages), 1)

    def test_parse_multiline_and_zip(self):
        chat_text = (
            "14/06/2026, 10:00\u202fpm - Alice: First line\n"
            "Second line continuation\n"
            "14/06/2026, 10:02\u202fpm - Bob: Sounds great! https://example.com/docs\n"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("_chat.txt", chat_text.encode("utf-8"))

        parsed = parse_whatsapp_bytes(buf.getvalue(), filename="WhatsApp Chat.zip")
        self.assertEqual(len(parsed.messages), 2)
        self.assertIn("Second line continuation", parsed.messages[0].text)
        self.assertEqual(parsed.messages[1].urls, ["https://example.com/docs"])

    def test_parse_invalid_chat_raises(self):
        with self.assertRaises(ValueError):
            parse_whatsapp_chat("just some random text without whatsapp timestamps")
