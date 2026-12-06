from rid import Candidate, Hypothesis, RIDFramework, RIDPipeline
from rid.lkr import SQLiteKnowledgeStore


def _good_evaluator(_candidate):
    return {
        "future_gains": [0.8, 0.9, 0.85, 0.88],
        "old_task_damages": [0.0, 0.01, 0.0, 0.01],
    }


def test_pipeline_commits_to_sqlite_and_recovers_version(tmp_path):
    database = tmp_path / "rid-knowledge.sqlite3"
    with SQLiteKnowledgeStore(database, {"knowledge": "initial"}) as store:
        framework = RIDFramework({}, knowledge_store=store)
        pipeline = RIDPipeline({}, framework=framework)
        pipeline.register_proposal(
            Candidate("sqlite-candidate", "persist tested relation"),
            Hypothesis("sqlite-hypothesis", "the relation improves transfer"),
            ["experiment:sqlite-run"],
        )
        pipeline.review_hypothesis(
            "sqlite-hypothesis", accepted=True, note="Reviewed for persistence test"
        )
        run = pipeline.run_validated(_good_evaluator, _good_evaluator)
        assert run.engine_run.committed_version == 1
        assert store.current.version == 1
        assert store.current.state["last_applied_candidate"] == "sqlite-candidate"
        assert store.verify_integrity()

    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.current.version == 1
        assert reopened.current.state["last_applied_candidate"] == "sqlite-candidate"
        assert reopened.verify_integrity()



def test_pipeline_persists_validated_candidate_transform_to_sqlite(tmp_path):
    database = tmp_path / "rid-graph-transform.sqlite3"
    initial = {
        "graph": {
            "nodes": ["a", "b"],
            "relationships": [{"source": "a", "target": "b"}],
        }
    }

    def transform(candidate, state):
        updated = dict(state["graph"])
        updated["relationships"] = [
            *updated["relationships"],
            {"source": "b", "target": "a"},
        ]
        return {
            "graph": updated,
            "graph_commit_candidate": candidate.candidate_id,
        }

    with SQLiteKnowledgeStore(database, initial) as store:
        framework = RIDFramework(
            {},
            knowledge_store=store,
            candidate_commit_transform=transform,
        )
        pipeline = RIDPipeline({}, framework=framework)
        pipeline.register_proposal(
            Candidate("sqlite-graph-edit", "add reverse relation"),
            Hypothesis("sqlite-graph-hypothesis", "reverse relation helps"),
            ["experiment:graph-commit"],
        )
        pipeline.review_hypothesis(
            "sqlite-graph-hypothesis", accepted=True, note="Reviewed"
        )
        run = pipeline.run_validated(_good_evaluator, _good_evaluator)
        assert run.engine_run.committed_version == 1
        assert len(store.current.state["graph"]["relationships"]) == 2
        assert store.current.state["graph_commit_candidate"] == "sqlite-graph-edit"
        assert store.verify_integrity()

    with SQLiteKnowledgeStore(database) as reopened:
        assert len(reopened.current.state["graph"]["relationships"]) == 2
        assert reopened.current.state["graph_commit_candidate"] == "sqlite-graph-edit"
        assert reopened.verify_integrity()
