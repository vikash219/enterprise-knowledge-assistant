from fastapi.testclient import TestClient
from agent import Document,KnowledgeBase
from server import create_app
import unittest
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.api=TestClient(create_app(KnowledgeBase([Document("a","France","Paris is the capital of France.","team-0"),Document("b","Germany","Berlin is the capital of Germany.","team-1")])))
    def test_api_response(self):
        r=self.api.post("/api/ask",json={"question":"France capital","role":"team-0","scope":"France"}).json()
        self.assertEqual(r["status"],"EVIDENCE")
        self.assertEqual(r["citations"][0]["id"],"a")
    def test_wrong_role(self):
        r=self.api.post("/api/ask",json={"question":"France capital","role":"team-1","scope":"France"}).json()
        self.assertEqual(r["status"],"DENIED")
        self.assertEqual(r["citations"],[])
    def test_bad_role(self):
        self.assertEqual(self.api.post("/api/ask",json={"question":"France","role":"admin"}).status_code,422)
    def test_files(self):
        self.assertEqual(self.api.get("/").status_code,200)
        self.assertEqual(self.api.get("/agent.py").status_code,404)
if __name__=="__main__":unittest.main()
