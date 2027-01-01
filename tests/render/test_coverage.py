"""Full-well coverage rows. D104, D74, UXC6.

The row mapping is depth_pixels, the helper bin_curve uses. Gap classes come
from the interval summaries. The changed gutter comes from bin_curve.
A row with no sample takes the samples that mapping places on either side.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy

from polish.model.states import GapClass, SampleStatus, StageStatus
from polish.pipeline.run import run_well
from polish.render import bin_curve, combine_rows, coverage_rows, depth_pixels
from polish.render.coverage import RowBody
from polish.stages.s04_validity import IntervalSpan

_M = SampleStatus.MEASURED
_A = SampleStatus.ABSENT
_I = SampleStatus.INVALID
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_WHEN = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def _span(status: SampleStatus, gap: GapClass | None, start: int, end: int, depths: numpy.ndarray) -> IntervalSpan:
    return IntervalSpan(
        status=status,
        gap_class=gap,
        sample_start=start,
        sample_end=end,
        depth_at_start=float(depths[start]),
        depth_at_end=float(depths[end - 1]),
    )


def test_one_interior_gap_marks_its_row_and_outside_interval_does_not():
    """A one-sample interior gap is a gap row. Outside the logged interval is not. D104, UXC6."""

    count = 20_000
    rows = 400
    depths = numpy.arange(count, dtype=float)
    top = float(depths[0])
    bottom = float(depths[-1])
    gap_at = 10_000
    outside_end = 200
    statuses = (_A,) * outside_end + (_M,) * (gap_at - outside_end) + (_A,) + (_M,) * (count - gap_at - 1)
    summaries = (
        _span(_A, GapClass.OUTSIDE_INTERVAL, 0, outside_end, depths),
        _span(_M, None, outside_end, gap_at, depths),
        _span(_A, GapClass.AMBIGUOUS, gap_at, gap_at + 1, depths),
        _span(_M, None, gap_at + 1, count, depths),
    )
    built = coverage_rows(depths, numpy.ones(count), statuses, summaries, rows)
    _inside, pixel = depth_pixels(depths, top, bottom, rows)
    assert built.body[int(pixel[gap_at])] is RowBody.GAP
    outside_rows = {int(item) for item in pixel[:outside_end]}
    measured_rows = {int(item) for item in pixel[outside_end:]}
    only_outside = outside_rows - measured_rows
    assert only_outside
    for row in only_outside:
        assert built.body[row] is RowBody.NOT_LOGGED
    binned = bin_curve(depths, numpy.ones(count), statuses, top, bottom, rows)
    assert built.modified == tuple(bool(item) for item in binned.any_modified)


def test_three_created_samples_mark_the_gutter_at_full_well():
    """Three created samples in 20,000 mark the gutter of their rows. D74, D104."""

    count = 20_000
    rows = 400
    depths = numpy.arange(count, dtype=float)
    created_at = (100, 10_000, 19_900)
    statuses_list = [_M] * count
    for index in created_at:
        statuses_list[index] = SampleStatus.CREATED
    statuses = tuple(statuses_list)
    summaries = (_span(_M, None, 0, count, depths),)
    built = coverage_rows(depths, numpy.ones(count), statuses, summaries, rows)
    _inside, pixel = depth_pixels(depths, float(depths[0]), float(depths[-1]), rows)
    marked = {int(pixel[index]) for index in created_at}
    assert marked
    for row in marked:
        assert built.modified[row] is True
        assert built.any_created[row] is True
    untouched = set(range(rows)) - marked
    assert untouched
    assert built.modified[next(iter(untouched))] is False
    binned = bin_curve(depths, numpy.ones(count), statuses, float(depths[0]), float(depths[-1]), rows)
    assert built.modified == tuple(bool(item) for item in binned.any_modified)


def test_a_gap_is_placed_by_depth_pixels_not_by_sample_index():
    """The gap row is the helper's pixel, on an uneven grid. D74, D104."""

    depths = numpy.array([0.0, 1.0, 2.0, 100.0])
    statuses = (_M, _M, _M, _A)
    summaries = (
        _span(_M, None, 0, 3, depths),
        _span(_A, GapClass.DROPOUT, 3, 4, depths),
    )
    built = coverage_rows(depths, numpy.ones(4), statuses, summaries, 10)
    _inside, pixel = depth_pixels(depths, 0.0, 100.0, 10)
    assert int(pixel[3]) == 9
    assert built.body[9] is RowBody.GAP
    assert built.body[0] is RowBody.MEASURED


def test_an_invalid_value_is_drawn_as_measured():
    """Invalid is a measured body, and it does not blacken the gutter. D104."""

    depths = numpy.arange(4, dtype=float)
    summaries = (_span(_I, None, 0, 4, depths),)
    built = coverage_rows(depths, numpy.ones(4), (_I,) * 4, summaries, 4)
    assert built.body == (RowBody.MEASURED,) * 4
    assert built.modified == (False,) * 4


def test_a_stack_row_is_a_gap_when_any_member_has_one():
    """One interior gap and one outside interval at the same depth: the stack row is a gap. D104, UXC6."""

    count = 400
    depths = numpy.arange(count, dtype=float)
    at = 200
    measured = (_M,) * count
    gap_statuses = measured[:at] + (_A,) + measured[at + 1 :]
    outside_statuses = measured[:at] + (_A,) + measured[at + 1 :]
    gap_rows = coverage_rows(
        depths,
        numpy.ones(count),
        gap_statuses,
        (
            _span(_M, None, 0, at, depths),
            _span(_A, GapClass.AMBIGUOUS, at, at + 1, depths),
            _span(_M, None, at + 1, count, depths),
        ),
        count,
    )
    outside_rows = coverage_rows(
        depths,
        numpy.ones(count),
        outside_statuses,
        (
            _span(_M, None, 0, at, depths),
            _span(_A, GapClass.OUTSIDE_INTERVAL, at, at + 1, depths),
            _span(_M, None, at + 1, count, depths),
        ),
        count,
    )
    plain = coverage_rows(depths, numpy.ones(count), measured, (_span(_M, None, 0, count, depths),), count)
    _inside, pixel = depth_pixels(depths, float(depths[0]), float(depths[-1]), count)
    row = int(pixel[at])
    assert gap_rows.body[row] is RowBody.GAP
    assert outside_rows.body[row] is RowBody.NOT_LOGGED
    assert plain.body[row] is RowBody.MEASURED
    stacked = combine_rows((gap_rows, outside_rows, plain))
    assert stacked.body[row] is RowBody.GAP
    assert GapClass.AMBIGUOUS in stacked.gap_classes[row]
    assert stacked.modified[row] is False


def test_two_measured_samples_are_measured_on_every_row():
    """Two measured samples fill all 400 rows, including the rows between them. D104."""

    depths = numpy.array([0.0, 100.0])
    summaries = (_span(_M, None, 0, 2, depths),)
    built = coverage_rows(depths, numpy.ones(2), (_M, _M), summaries, 400)
    assert built.body == (RowBody.MEASURED,) * 400
    assert built.modified == (False,) * 400


def test_one_interior_absent_sample_is_a_gap_only_between_its_neighbours():
    """A 50-sample curve: the gap is the rows between the absent sample's neighbours. D104."""

    count = 50
    rows = 400
    depths = numpy.linspace(0.0, float(count - 1), count)
    gap_at = count // 2
    statuses = tuple(_A if index == gap_at else _M for index in range(count))
    summaries = (
        _span(_M, None, 0, gap_at, depths),
        _span(_A, GapClass.AMBIGUOUS, gap_at, gap_at + 1, depths),
        _span(_M, None, gap_at + 1, count, depths),
    )
    built = coverage_rows(depths, numpy.ones(count), statuses, summaries, rows)
    _inside, pixel = depth_pixels(depths, float(depths[0]), float(depths[-1]), rows)
    above = int(pixel[gap_at - 1])
    below = int(pixel[gap_at + 1])
    assert above < int(pixel[gap_at]) < below
    for row in range(rows):
        if above < row < below:
            assert built.body[row] is RowBody.GAP
            assert built.gap_classes[row] == (GapClass.AMBIGUOUS,)
        else:
            assert built.body[row] is RowBody.MEASURED
            assert built.gap_classes[row] == ()


def test_an_empty_row_unions_the_changed_flags_of_the_samples_beside_it():
    """The gutter on an empty row is the union of the samples on either side. D74, D104."""

    depths = numpy.array([0.0, 50.0, 100.0])
    statuses = (SampleStatus.CREATED, _M, SampleStatus.CHANGED)
    summaries = (_span(_M, None, 0, 3, depths),)
    rows = 40
    built = coverage_rows(depths, numpy.ones(3), statuses, summaries, rows)
    _inside, pixel = depth_pixels(depths, 0.0, 100.0, rows)
    first, middle, last = (int(pixel[index]) for index in range(3))
    assert first < middle < last
    assert list(range(first + 1, middle))
    assert list(range(middle + 1, last))
    for row in range(first + 1, middle):
        assert built.body[row] is RowBody.MEASURED
        assert built.any_created[row] is True
        assert built.any_changed[row] is False
        assert built.modified[row] is True
    for row in range(middle + 1, last):
        assert built.body[row] is RowBody.MEASURED
        assert built.any_changed[row] is True
        assert built.any_created[row] is False
        assert built.modified[row] is True
    assert built.any_created[first] is True
    assert built.any_changed[middle] is False
    assert built.any_created[middle] is False
    assert built.any_changed[last] is True


def test_lfp_coverage_rows_build_within_five_seconds(tmp_path: Path):
    """Every curve of 159-19A_LFP.las at 400 rows. The limit is 5 s. D104."""

    path = _FIXTURES / "159-19A_LFP.las"
    tables = tmp_path / "tables"
    app = tmp_path / "app"
    tables.mkdir()
    app.mkdir()
    run = run_well(path, read_at=_WHEN, app_data=app, local_tables_directory=tables)
    assert run.validity is not None and run.validity.status is StageStatus.COMPLETE
    dataset = run.ingest.dataset
    assert dataset is not None
    started = time.perf_counter()
    for index, curve in enumerate(dataset.curves):
        assessed = run.validity.curves[index]
        statuses = tuple(sample.status for sample in assessed.samples)
        coverage_rows(dataset.grid.values, curve.values, statuses, assessed.summaries, 400)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"{elapsed:.3f} s for {len(dataset.curves)} curves"
