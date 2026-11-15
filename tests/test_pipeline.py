"""Tests for the pipeline CLI and stage selection."""

import argparse

import pytest

from lecturelens import pipeline


def parse(*argv):
    return pipeline.build_parser().parse_args(list(argv))


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        pipeline.main(["--help"])
    assert exc.value.code == 0
    assert "LectureLens" in capsys.readouterr().out


def test_no_source_prints_help_and_fails(capsys):
    assert pipeline.main([]) == 1
    assert "usage" in capsys.readouterr().out.lower()


def test_status_lists_every_stage(capsys):
    assert pipeline.main(["--status"]) == 0
    out = capsys.readouterr().out
    for stage in pipeline.STAGES:
        assert stage.name in out


def test_list_stages_is_one_name_per_line(capsys):
    assert pipeline.main(["--list-stages"]) == 0
    names = capsys.readouterr().out.split()
    assert names == [stage.name for stage in pipeline.STAGES]


def test_stage_names_are_unique():
    names = [stage.name for stage in pipeline.STAGES]
    assert len(names) == len(set(names))


def test_stages_are_in_phase_order():
    phases = [stage.phase for stage in pipeline.STAGES]
    assert phases == sorted(phases)


def test_from_stage_drops_earlier_stages():
    selected = pipeline.select_stages(parse("x.mp4", "--from-stage", "align"))
    assert [s.name for s in selected] == ["align", "fuse", "notes", "quiz",
                                          "concept_map", "export"]


def test_stages_filter_keeps_pipeline_order():
    selected = pipeline.select_stages(parse("x.mp4", "--stages", "notes,ingest"))
    assert [s.name for s in selected] == ["ingest", "notes"]


@pytest.mark.parametrize(
    "args", [("x.mp4", "--stages", "nonsense"), ("x.mp4", "--from-stage", "nonsense")]
)
def test_unknown_stage_names_are_rejected(args):
    with pytest.raises(SystemExit):
        pipeline.select_stages(parse(*args))


def test_run_reports_pending_stages_without_crashing(tmp_path, capsys, monkeypatch):
    """An unbuilt stage is reported, and the run still exits 0.

    This used to drive a real pipeline run, which was safe only while every
    stage was unbuilt and nothing executed. With all sixteen built it started
    downloading a video inside the test suite. The behaviour under test is the
    reporting, so the stages are stubbed and nothing runs.
    """
    monkeypatch.setattr(pipeline, "STAGES", [
        pipeline.Stage("built", 1, "a stage that exists", run=lambda ctx: {"ok": True}),
        pipeline.Stage("pending", 7, "a stage not written yet"),
    ])
    monkeypatch.setattr(
        pipeline, "STAGES_BY_NAME", {s.name: s for s in pipeline.STAGES}
    )
    args = argparse.Namespace(
        source="lecture.mp4", config=None, output=None, stages=None,
        from_stage=None, device="cpu", no_cache=False, status=False,
        list_stages=False, verbose=False,
    )
    monkeypatch.setattr(
        pipeline.Config, "resolve_path", lambda self, dotted: tmp_path
    )

    assert pipeline.run(args) == 0
    out = capsys.readouterr().out
    assert "not built yet" in out
    assert "phase 7" in out


def test_a_run_with_everything_built_reports_no_pending_stages(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(pipeline, "STAGES", [
        pipeline.Stage("built", 1, "a stage that exists", run=lambda ctx: {"ok": True}),
    ])
    monkeypatch.setattr(
        pipeline, "STAGES_BY_NAME", {s.name: s for s in pipeline.STAGES}
    )
    args = argparse.Namespace(
        source="lecture.mp4", config=None, output=None, stages=None,
        from_stage=None, device="cpu", no_cache=False, status=False,
        list_stages=False, verbose=False,
    )
    monkeypatch.setattr(
        pipeline.Config, "resolve_path", lambda self, dotted: tmp_path
    )

    assert pipeline.run(args) == 0
    out = capsys.readouterr().out
    assert "not built yet" not in out
    assert "Ran 1 stage" in out
