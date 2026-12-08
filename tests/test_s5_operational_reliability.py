"""S5 process-level SQLite persistence stress test; not a distributed-systems certification."""
import os
import subprocess
import sys
from pathlib import Path
from rid.lkr.sqlite_store import SQLiteKnowledgeStore


def test_s5_independent_process_writers_preserve_all_commits(tmp_path):
    database=tmp_path/"multi-process.sqlite"
    with SQLiteKnowledgeStore(database,{"root":True}):
        pass
    source_root=str(Path(__file__).resolve().parents[1]/"src")
    env=os.environ.copy()
    env["PYTHONPATH"]=source_root+os.pathsep+env.get("PYTHONPATH","")
    child=r'''
import sys
from rid.core.evaluation import Candidate,evaluate_candidate
from rid.lkr.sqlite_store import SQLiteKnowledgeStore
path,index=sys.argv[1],int(sys.argv[2])
with SQLiteKnowledgeStore(path) as store:
    result=evaluate_candidate(Candidate(f"process-{index}",f"process {index} update"),
        [0.6,0.7,0.65],[0.0,0.0,0.0])
    version=store.apply(result,{f"writer_{index}":True})
    print(version.version)
'''
    processes=[subprocess.Popen([sys.executable,"-c",child,str(database),str(i)],
        env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in range(4)]
    outputs=[p.communicate(timeout=40) for p in processes]
    assert [p.returncode for p in processes]==[0,0,0,0],outputs
    with SQLiteKnowledgeStore(database) as restored:
        assert restored.current.version==4
        assert len(restored.history)==5
        assert all(restored.current.state[f"writer_{i}"] for i in range(4))
        assert restored.verify_integrity()
        assert restored._db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
