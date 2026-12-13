import json

from quad_brain.maintenance_board import MaintenanceBoard
from tests.brain.test_adaptive_round2 import EngineHarness


class MaintenanceTests(EngineHarness):
    def test_authorized_research_turn_stores_and_proposes_secondary_repair(self):
        self.add_agent("Q07")
        self.submit("control.resume",{})
        self.submit("research.open",{"task_id":"T","title":"Baseline","objective":"Compare two runs."})
        eng = self.engine({"Q07":lambda d:"The two baselines match.\nEVIDENCE: run 1 and run 2\n"
                         "COMPARE: time differed by one percent.\nFALSIFY: rerun with a fixed seed.\n"
                         "QUAD-ISSUE: delayed notice :: wake collector :: time a file rename\nDONE"})
        folder = self.root / "00_QUAD_GELISTIRME"
        folder.mkdir()
        board = MaintenanceBoard(folder)
        eng.ports["maintenance_board"] = board
        eng._step_schedule_and_dispatch([])
        reports = list(folder.rglob("issue-*.json"))
        self.assertEqual(len(reports),1)
        issue = json.loads(reports[0].read_text(encoding="utf-8"))
        self.assertEqual(issue["author"],"Q07")
        self.assertEqual(self.snap()["research"]["tasks"]["maintenance-"+issue["issue_id"]]["status"],"proposed")
        fixed = f"QUAD-FIX: {issue['issue_id']} :: watcher patch :: test file"
        self.assertEqual(board.record("other","A",1,"d","sha",fixed),[])
        self.assertEqual(board.record("org1","A",1,"d","sha","\x60\x60\x60\n"+fixed+"\n\x60\x60\x60"),[])
        self.assertEqual(board.record("org1","A",1,"d","sha",fixed),board.record("org1","A",1,"d","sha",fixed))
