from rid import Candidate, Hypothesis, RIDFramework, RIDPipeline
from tests.pg_helpers import PostgresTestStore


def _good_evaluator(_candidate):
    return {
        "future_gains": [0.8, 0.9, 0.85, 0.88],
        "old_task_damages": [0.0, 0.01, 0.0, 0.01],
    }


def test_pipeline_commits_to_postgres_and_recovers_version(tmp_path):
    database = tmp_path / "rid-knowledge.postgres3"
    with PostgresTestStore(database, {"knowledge": "initial"}) as store:
        framework = RIDFramework({}, knowledge_store=store)
        pipeline = RIDPipeline({}, framework=framework)
        pipeline.register_proposal(
            Candidate("postgres-candidate", "persist tested relation"),
            Hypothesis("postgres-hypothesis", "the relation improves transfer"),
            ["experiment:postgres-run"],
        )
        pipeline.review_hypothesis(
            "postgres-hypothesis", accepted=True, note="Reviewed for persistence test"
        )
        run = pipeline.run_validated(_good_evaluator, _good_evaluator)
        assert run.engine_run.committed_version == 1
        assert store.current.version == 1
        assert store.current.state["last_applied_candidate"] == "postgres-candidate"
        assert store.verify_integrity()

    with PostgresTestStore(database) as reopened:
        assert reopened.current.version == 1
        assert reopened.current.state["last_applied_candidate"] == "postgres-candidate"
        assert reopened.verify_integrity()



def test_pipeline_persists_validated_candidate_transform_to_postgres(tmp_path):
    database = tmp_path / "rid-graph-transform.postgres3"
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

    with PostgresTestStore(database, initial) as store:
        framework = RIDFramework(
            {},
            knowledge_store=store,
            candidate_commit_transform=transform,
        )
        pipeline = RIDPipeline({}, framework=framework)
        pipeline.register_proposal(
            Candidate("postgres-graph-edit", "add reverse relation"),
            Hypothesis("postgres-graph-hypothesis", "reverse relation helps"),
            ["experiment:graph-commit"],
        )
        pipeline.review_hypothesis(
            "postgres-graph-hypothesis", accepted=True, note="Reviewed"
        )
        run = pipeline.run_validated(_good_evaluator, _good_evaluator)
        assert run.engine_run.committed_version == 1
        assert len(store.current.state["graph"]["relationships"]) == 2
        assert store.current.state["graph_commit_candidate"] == "postgres-graph-edit"
        assert store.verify_integrity()

    with PostgresTestStore(database) as reopened:
        assert len(reopened.current.state["graph"]["relationships"]) == 2
        assert reopened.current.state["graph_commit_candidate"] == "postgres-graph-edit"
        assert reopened.verify_integrity()
