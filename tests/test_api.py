import unittest

from starlette.testclient import TestClient

from whatsapp_nlp.app import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_homepage_and_health(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("ChatPulse", r.text)

        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

    def test_sample_search_and_export_flow(self):
        res = self.client.post("/api/analyze/sample", json={"sample_id": "startup_team_chat"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        session_id = data["session_id"]
        self.assertEqual(data["overview"]["format_detected"], "ios")

        search_res = self.client.post(
            "/api/search",
            json={"session_id": session_id, "query": "canary", "only_links": True},
        )
        self.assertEqual(search_res.status_code, 200)
        self.assertEqual(search_res.json()["count"], 1)

        html_res = self.client.get(f"/api/export/report?session_id={session_id}&format=html")
        self.assertEqual(html_res.status_code, 200)
        self.assertIn("Acme Product Launch Team", html_res.text)

        json_res = self.client.get(f"/api/export/report?session_id={session_id}&format=json")
        self.assertEqual(json_res.status_code, 200)
        self.assertEqual(json_res.json()["title"], "Acme Product Launch Team")

    def test_upload_and_paste_endpoints(self):
        txt = (
            "05/11/2026, 10:00 am - Nina: Excited to test the upload feature! 🚀\n"
            "05/11/2026, 10:01 am - Omar: Works super cleanly, thank you!\n"
        ).encode("utf-8")

        up = self.client.post("/api/analyze/upload", files={"file": ("group.txt", txt, "text/plain")})
        self.assertEqual(up.status_code, 200)
        self.assertEqual(up.json()["overview"]["total_messages"], 2)

        paste = self.client.post(
            "/api/analyze/text",
            json={"title": "Quick Paste", "text": txt.decode("utf-8")},
        )
        self.assertEqual(paste.status_code, 200)
        self.assertEqual(paste.json()["title"], "Quick Paste")
