import unittest
from agent import *
class FakeReranker:
    def score(self,q,ds):return [2 if "correct" in d else -1 for d in ds]
class FakeEmbed:
    def embed(self,texts):
        return np.array([[0.,1.] if "other" in x else [1.,0.] for x in texts],dtype=np.float32)
class BadPlanner:
    def decide(self,state):return "answer"
class BrokenPlanner:
    def decide(self,state):raise ValueError("bad")
class Tests(unittest.TestCase):
    def setUp(self):
        self.docs=[Document("a","policy","correct leave policy", "team-0"),Document("b","restricted","correct leave policy secret","team-1"),Document("c","policy","other vacation notice","team-0")]
        self.kb=KnowledgeBase(self.docs,FakeEmbed(),FakeReranker())
    def test_acl_before_retrieval(self):
        self.assertEqual(self.kb.lexical("leave","team-0"),["a"])
        self.assertNotIn("b",self.kb.semantic("leave","team-0"))
        self.assertEqual(self.kb.verify("leave","team-0",["b"]),[])
    def test_citation(self):
        r=run_agent(self.kb,"leave","team-0")
        self.assertEqual(r["status"],"EVIDENCE");self.assertEqual(r["citations"][0]["id"],"a");self.assertEqual(r["citations"][0]["sha256"],self.docs[0].sha256)
    def test_scope_denied(self):
        self.assertEqual(run_agent(self.kb,"leave","team-0","restricted")["status"],"DENIED")
    def test_unknown_role(self):
        self.assertEqual(run_agent(self.kb,"leave","admin")["status"],"DENIED")
    def test_forbidden_direct_lookup(self):
        with self.assertRaises(PermissionError):self.kb.quote("team-0","b")
    def test_unverified_answer(self):
        self.assertEqual(run_agent(self.kb,"leave","team-0",planner=BadPlanner())["status"],"ABSTAIN")
    def test_planner_error(self):
        self.assertEqual(run_agent(self.kb,"leave","team-0",planner=BrokenPlanner())["status"],"ABSTAIN")
    def test_retry(self):
        r=run_agent(self.kb,"vacation","team-0")
        self.assertIn("semantic",[x["action"] for x in r["trace"]]);self.assertEqual(r["status"],"EVIDENCE")
    def test_budget(self):
        self.assertEqual(run_agent(self.kb,"leave","team-0",max_steps=1)["status"],"ABSTAIN")
    def test_threshold(self):
        self.assertEqual(run_agent(self.kb,"leave","team-0",threshold=99)["status"],"ABSTAIN")
    def test_query_validation(self):
        with self.assertRaises(ValueError):run_agent(self.kb," ","team-0")
if __name__=="__main__":unittest.main()
