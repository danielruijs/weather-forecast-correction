"""The numpy-only parts of the WN2 latent extraction (#17): months, snapshot times, source and region."""

from datetime import UTC, datetime, timedelta

import numpy as np

from forecast_correction.wn2 import WB2_END, extract


def test_months_cover_the_span():
    m = extract.months()
    assert m[0] == "2016-10" and m[-1] == "2026-11" and len(m) == 122
    assert "2016-12" in m and "2017-01" in m and len(set(m)) == len(m) and m == sorted(m)
    span = (datetime(2020, 12, 15, tzinfo=UTC), datetime(2021, 2, 1, tzinfo=UTC))
    assert extract.months(span) == ["2020-12", "2021-01", "2021-02"]


def test_snapshot_times():
    jan = extract.snapshot_times("2021-01")
    assert len(jan) == 31 * 4 and jan[0] == datetime(2021, 1, 1, tzinfo=UTC) and jan[-1] == datetime(2021, 1, 31, 18, tzinfo=UTC)
    assert all(t.hour % 6 == 0 and t.minute == 0 for t in jan)
    assert len(extract.snapshot_times("2024-02")) == 29 * 4  # leap year
    assert extract.snapshot_times("2020-12")[-1] == datetime(2020, 12, 31, 18, tzinfo=UTC)  # December → January
    # clipped to the span at both ends
    assert extract.snapshot_times("2016-10") == [datetime(2016, 10, 31, h, tzinfo=UTC) for h in (0, 6, 12, 18)]
    assert extract.snapshot_times("2026-11")[-1] == datetime(2026, 11, 22, 18, tzinfo=UTC)
    assert extract.snapshot_times("2030-01") == []


def test_all_months_give_every_snapshot_once():
    times = [t for m in extract.months() for t in extract.snapshot_times(m)]
    assert len(times) == len(set(times)) == int((extract.SPAN[1] - extract.SPAN[0]) / extract.STEP) + 1
    assert all(b - a == extract.STEP for a, b in zip(times, times[1:]))


def test_source_switches_after_weatherbench2_ends():
    assert extract.source_for(WB2_END) == "wb2"  # both inputs (WB2_END − 6 h, WB2_END) still in WB2
    assert extract.source_for(WB2_END + timedelta(hours=6)) == "arco"
    assert extract.source_for(datetime(2016, 10, 31, tzinfo=UTC)) == "wb2"
    assert extract.source_for(datetime(2026, 11, 1, tzinfo=UTC)) == "arco"


def test_region_nodes_include_every_station_node():
    lat = np.array([60.0, 62.0, 40.0, 60.0, 80.0])
    lon = np.array([15.0, 20.0, 15.0, -170.0, 15.0])  # node 3 at 190° E, outside the box
    region = extract.region_nodes(lat, lon, np.array([[0, 4], [1, 0]]))
    assert region.tolist() == [0, 1, 4]  # 0, 1 inside; 4 outside but a station node; 2, 3 neither
    assert extract.region_nodes(lat, lon, np.array([[0]]), box=(55, 65, 185, 195)).tolist() == [0, 3]


def test_version_name():
    assert extract.version_name() == "mini2023_seed0" and extract.version_name("2024", 1) == "mini2024_seed1"
