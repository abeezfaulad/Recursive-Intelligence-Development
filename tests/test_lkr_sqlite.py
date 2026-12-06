import pytest
from rid.core.evaluation import Candidate,evaluate_candidate
from rid.lkr.sqlite_store import SQLiteKnowledgeStore

def _accepted():
    return evaluate_candidate(Candidate("add","add"),[.5,.6],[0,0])

def test_sqlite_store_persists_versions_and_reopens(tmp_path):
    path=tmp_path/"rid.sqlite"
    store=SQLiteKnowledgeStore(path,{"items":1})
    assert store.apply(_accepted(),{"items":2}).version==1
    store.close()
    with SQLiteKnowledgeStore(path) as reopened:
        assert reopened.current.state["items"]==2
        assert reopened.verify_integrity()

def test_sqlite_store_rollback_preserves_history(tmp_path):
    with SQLiteKnowledgeStore(tmp_path/"rid.sqlite",{"items":1}) as store:
        store.apply(_accepted(),{"items":2})
        store.rollback(0)
        assert store.current.state["items"]==1
        assert len(store.history)==2

def test_sqlite_store_rejects_unsafe_commit(tmp_path):
    with SQLiteKnowledgeStore(tmp_path/"rid.sqlite",{}) as store:
        rejected=evaluate_candidate(Candidate("bad","bad"),[-1,-1],[0,0])
        with pytest.raises(ValueError,match="failed evaluation"):
            store.apply(rejected,{})

def test_sqlite_store_requires_initial_state_for_new_database(tmp_path):
    with pytest.raises(ValueError,match="initial_state"):
        SQLiteKnowledgeStore(tmp_path/"new.sqlite")

def test_sqlite_store_backup(tmp_path):
    path=tmp_path/"rid.sqlite"; backup=tmp_path/"backup.sqlite"
    with SQLiteKnowledgeStore(path,{"items":1}) as store:
        store.apply(_accepted(),{"items":2})
        store.backup(backup)
    with SQLiteKnowledgeStore(backup) as restored:
        assert restored.current.state["items"]==2

def test_engine_can_use_sqlite_store(tmp_path):
    from rid import RIDFramework
    store=SQLiteKnowledgeStore(tmp_path/"engine.sqlite",{"items":1})
    rid=RIDFramework({"ignored":True},retention_budget=.1,knowledge_store=store)
    from rid.sfs import Candidate
    result=rid.evaluate_and_apply(
        [Candidate("persisted","persisted update")],
        lambda _: {"future_gains":[.5,.6,.55],"old_task_damages":[0,0,0]},
    )
    assert result.committed_version==1
    assert store.current.state["last_applied_candidate"]=="persisted"
    store.close()
