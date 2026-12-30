import io
import urllib.error
from datetime import date, datetime
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from localecovid import data, er_revisions, er_share, holiday, hospitals, hub_pr, network, wave, weekly
from localecovid.clues import CLUES, Context
from localecovid.corrections import NewestWeek
from localecovid.data import ADMISSIONS, ER, History
from localecovid.locales import CODES
from localecovid.models.ridge_growth import ridge
from localecovid.scoring import LEVELS, QUICK_LEVELS, fill_levels, wis
from localecovid.submission import build, build_model, correction, current_round, load_config, locale_models

REF = pd.Timestamp("2026-01-10")
CONFIG = {k: v for k, v in load_config().items() if k != "network"}   # the network has its own tests
STATES = {"NY": "36", "CA": "06", "PA": "42", "OH": "39"}
SMALL = {**CONFIG, "locales": {**{k: False for k in CODES if k not in STATES}, "US": "own_past"}}


def fake_history(after=1.0):
    """Two and a half years of made-up data, released weekly. `after` scales everything released past the test deadline."""
    n, rng, rows = 130, np.random.default_rng(0), []
    weeks = pd.date_range("2023-10-07", periods=n, freq="7D")
    curves = {loc: 200 + 180 * np.cos(2 * np.pi * (np.arange(n) - 14 - k) / 26) + rng.normal(0, 8, n) for k, loc in enumerate(STATES.values())}
    curves["US"] = 10 * sum(curves.values())
    for i in range(110, n):
        as_of = weeks[i] + pd.Timedelta(days=4)
        k = after if as_of > REF - pd.Timedelta(days=3) else 1.0
        for loc, x in curves.items():
            for target, scale in ((ADMISSIONS, 1), (ER, 1e-4 if loc != "US" else 2.5e-6)):
                rows.append(pd.DataFrame({"as_of": as_of, "target": target, "target_end_date": weeks[:i + 1], "location": loc,
                                          "observation": np.maximum(x[:i + 1], 1) * scale * k}))
    return History(pd.concat(rows))


NO_ER = {k: v for k, v in SMALL.items() if k != "er_share"}
HISTORY = fake_history()


def test_ridge_and_score_match_hand_calculations():
    X = np.c_[np.zeros(3), [10., 20, -10]]
    assert ridge(X, np.array([6., 9, -4]), np.ones(3), 100.0)[1] == pytest.approx(280 / 700)
    assert wis(np.full(23, 900.), 900.) == 0 and wis(np.full(23, 900.), 1000.) == pytest.approx(100)


@pytest.mark.parametrize("recipe,loc", [("own_past", "US"), ("shared_start", "36"), ("quantile_trees", "36")])
def test_later_data_cannot_change_a_forecast(recipe, loc):
    model = build_model(CONFIG, recipe)
    a, b = (model.forecast(h.snapshot(REF, correction(CONFIG)), loc, (0, 3)) for h in (HISTORY, fake_history(after=3.0)))
    assert np.isfinite(a).all() and np.array_equal(a, b)


@pytest.mark.parametrize("name", CLUES)
def test_clues_do_not_look_ahead(name):
    if name == "er_level":   # compared with the average gap over all known weeks: the same shift for every week, by design
        return
    s = HISTORY.snapshot(REF)
    full = CLUES[name](Context.build(s, "36"))
    s.admissions, s.er = s.admissions.iloc[:-10], s.er.iloc[:-10]
    for x, y in zip(full, CLUES[name](Context.build(s, "36"))):
        assert np.allclose(x[:-10], y, equal_nan=True)


def test_wave_clues_do_not_look_ahead_and_match_hand_calculation():
    s = HISTORY.snapshot(REF).admissions["36"]
    assert np.array_equal(wave.table(s)[:90], wave.table(s.iloc[:90]), equal_nan=True)
    t = wave.table(pd.Series([100.] * 10 + [200.] + [100.] * 49 + [10.] * 3 + [20., 40, 80]))[-1]
    assert t[0] == 3 and t[2] == pytest.approx(np.log(81 / 11))     # the low is the third week at 10; three weeks later it is 80
    assert 65 - t[3] in (10, 11, 12)   # the 200 of week 10 is in the 3-week averages of weeks 10 to 12, which tie


def test_holiday_clues_are_silent_outside_the_holidays():
    assert holiday.clues(pd.to_datetime(["2025-10-25", "2026-01-24", "2026-07-04"])).tolist() == [[0, 0]] * 3
    assert holiday.clues(pd.to_datetime(["2025-11-29", "2025-12-27", "2026-01-03"])).tolist() == [[1, 5], [5, 0], [6, 0]]
    assert holiday.thanksgiving(2026) == pd.Timestamp("2026-11-28")


def test_only_a_lone_implausible_drop_is_replaced():
    weeks = pd.date_range("2025-10-04", periods=8, freq="7D")
    now = pd.DataFrame({c: [100.] * 8 for c in ("36", "06", "42", "39")} | {"50": [6.] * 8, "US": [406.] * 8}, index=weeks)
    er = pd.DataFrame(.01, index=weeks, columns=["36", "06", "42", "39"])
    fails = lambda **k: NewestWeek(**({"bad_below": .35} | k)).failures(now, er)
    assert fails().empty
    now.loc[weeks[-1], ["36", "50"]] = 1.
    assert fails().round(6).to_dict() == {"36": 100.}      # not the small state, where 1 instead of 6 can be chance
    assert fails(bad_below=0).empty
    er.loc[weeks[-1], "36"] = .005
    assert fails().empty                                    # ER visits halved too: the drop is real
    er.loc[weeks[-1], "36"] = .01
    now.loc[weeks[-1], ["36", "06", "42", "39"]] = [30., 32, 34, 36]
    assert fails().empty                                    # every state fell: real


def test_average_is_halfway_between_its_parts():
    s = HISTORY.snapshot(REF)
    a, b, m = (build_model(CONFIG, r).forecast(s, "36", (1,)) for r in ("shared_start", "quantile_trees", "half_and_half"))
    assert np.allclose(m, (a + b) / 2)


def test_submission_format():
    t = build(NO_ER, HISTORY.snapshot(REF))
    assert list(t.columns) == ["reference_date", "target", "horizon", "location", "target_end_date", "output_type", "output_type_id", "value"]
    assert len(t) == 5 * 4 * 23 and set(t["target"]) == {"wk inc covid hosp"} and t["value"].dtype == "int64"
    assert (t.groupby(["location", "horizon"])["output_type_id"].apply(list).map(lambda x: x == list(LEVELS))).all()


def test_metadata_matches_the_config():
    path, content = hub_pr.metadata(CONFIG)
    text = content.decode()
    assert path == "model-metadata/kawrydav-covid26.yml" and 'team_abbr: "kawrydav"' in text and 'model_abbr: "covid26"' in text


def test_download_retries_temporary_errors_but_not_missing_files(monkeypatch):
    calls = []

    def fake(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 503, "busy", {}, None)
        return io.BytesIO(b"data")
    monkeypatch.setattr(data.urllib.request, "urlopen", fake); monkeypatch.setattr(data.time, "sleep", lambda s: None)
    assert data.fetch("x") == b"data" and len(calls) == 3


class FakeGitHub:
    """Just enough of the GitHub API for hub_pr."""
    def __init__(self):
        self.prs, self.files, self.branches = [], {}, set()

    restarted = ()

    def call(self, method, path, body=None):
        if method == "PATCH":
            name = path.split("/git/refs/heads/")[1]
            self.files, self.restarted = {k: v for k, v in self.files.items() if k[0] != name}, [*self.restarted, name]
            return 200, {}
        import base64
        if "/git/ref/heads/" in path:
            name = path.split("/git/ref/heads/")[1]
            return (200, {"object": {"sha": "abc"}}) if name == "main" or name in self.branches else (404, None)
        if path.endswith("/git/refs"):
            self.branches.add(body["ref"].split("heads/")[1]); return 201, {}
        if "/contents/" in path and method == "GET":
            f, ref = path.split("/contents/")[1].split("?ref=")
            got = self.files.get((ref, f))
            return (404, None) if got is None else (200, {"content": base64.b64encode(got).decode(), "sha": hub_pr.version(got)})
        if "/contents/" in path:
            self.files[(body["branch"], path.split("/contents/")[1])] = base64.b64decode(body["content"]); return 201, {}
        if "/pulls?" in path:
            return 200, [p for p in self.prs if f"head={p['head']}&" in path]
        if path.endswith("/pulls"):
            assert path == "/repos/CDCgov/covid19-forecast-hub/pulls"
            self.prs.append({**body, "state": "open", "html_url": "url"}); return 201, self.prs[-1]
        return 200, {}


def test_weekly_job_waits_saves_once_and_sends_once_before_the_moved_deadline(tmp_path):
    config = {**SMALL, "deadlines": {"2026-01-10": date(2026, 1, 12)}}
    h = fake_history()
    late_er = h.er.pop(pd.Timestamp("2026-01-07"))   # admissions out Wednesday, ER visits only on Monday
    at = lambda day, hour: datetime(2026, 1, day, hour, 30, tzinfo=weekly.EASTERN)
    assert current_round(config, at(11, 12)) == date(2026, 1, 10) and current_round({}, at(11, 12)) == date(2026, 1, 17)
    assert weekly.run(config, h, at(7, 21), tmp_path) == 0 and not list(tmp_path.iterdir())
    assert weekly.run(config, h, at(12, 21), tmp_path) == 1   # deadline day, 9:30 PM, still no data: alarm
    h.er[pd.Timestamp("2026-01-12")] = late_er
    assert weekly.run(config, h, at(12, 15), tmp_path) == 0
    saved, = tmp_path.iterdir()
    before = saved.read_bytes()
    assert weekly.run(config, h, at(12, 16), tmp_path) == 0 and saved.read_bytes() == before
    gh = FakeGitHub()
    hub_pr.submit(config, gh, at(12, 23), folder=tmp_path)   # 11:30 PM Monday: too late
    assert not gh.prs
    hub_pr.submit(config, gh, at(12, 16), folder=tmp_path); hub_pr.submit(config, gh, at(12, 17), folder=tmp_path)
    assert [p["title"] for p in gh.prs] == ["kawrydav-covid26 2026-01-10"]
    assert {f for _, f in gh.files} == {f"model-output/kawrydav-covid26/{saved.name}", "model-metadata/kawrydav-covid26.yml"}


def test_filling_in_levels_keeps_the_trained_ones_and_the_order():
    q = np.array([[0., 1, 5, 6, 9, 30, 31], [2.] * 7])
    full = fill_levels(q)
    assert full.shape == (2, 23) and np.allclose(full[:, np.isin(LEVELS, QUICK_LEVELS)], q) and (np.diff(full, axis=1) >= -1e-12).all()
    z = np.array([NormalDist().inv_cdf(float(a)) for a in LEVELS])
    assert np.allclose(fill_levels(z[np.isin(LEVELS, QUICK_LEVELS)]), z)   # a normal distribution comes back exactly


def test_quick_quantile_trees_agree_with_the_full_ones_on_the_shared_middle(monkeypatch):
    monkeypatch.setattr(np, "sort", np.asarray)   # unsorted, the levels trained in both modes are the same models
    s = HISTORY.snapshot(REF)
    full, quick = (build_model(CONFIG, {"recipe": "quantile_trees", "quick": k}).forecast(s, "36", (1,))[0] for k in (False, True))
    assert np.allclose(full[LEVELS == .5], quick[LEVELS == .5])


def test_nothing_submitted_uses_quick_mode():
    def parts(m):
        return [m] + [p for x in getattr(m, "models", []) for p in parts(x)]
    models = [p for m in locale_models(CONFIG).values() for p in parts(m)]
    assert any(hasattr(p, "quick") for p in models) and not any(getattr(p, "quick", False) for p in models)


def test_newest_week_is_raised_by_the_share_of_hospitals_missing():
    weeks = pd.date_range("2025-10-04", periods=8, freq="7D")
    now = pd.DataFrame({"36": [100.] * 8, "06": [200.] * 8, "42": [50.] * 8, "39": [50.] * 8, "17": [100.] * 8, "US": [500.] * 8}, index=weeks)
    counts = pd.DataFrame({"week": weeks[-1], "location": ["36", "06", "42", "39", "17"], "admissions": [100, 200, 50, 50, 99],
                           "hospitals": [40, 110, 20, 0, 10], "usual": [80, 100, 20, 20, 20], "weeks_old": 0})
    f = hospitals.factors(counts, now.iloc[-1])
    assert f.to_dict() == {"36": 2., "06": 1., "42": 1.}      # never lowered; none reporting, or counts of another release: left out
    table = pd.DataFrame({"revision": np.log1p(110) - np.log1p(100), "source": "all states"}, index=now.columns)
    up = lambda c, t: c.apply(now, c.use_hospitals(now, t, f)).iloc[-1]
    on, off = NewestWeek(by_hospitals=True), NewestWeek()
    assert up(on, table)["36"] == pytest.approx(200) and up(on, table)["17"] == pytest.approx(110) and up(off, table)["36"] == pytest.approx(110)
    assert up(on, table)["US"] == up(off, table)["US"]        # counts for only 3 of 5 states: too few for the US total
    f["39"] = 1.
    final = up(on, table)
    assert final["US"] == pytest.approx(500 * final.drop("US").sum() / 500)
    assert (on.apply(now, table).iloc[:-1] == now.iloc[:-1]).all().all()
    assert on.use_hospitals(now, table, f, skip=["36"]).loc["36", "source"] == "all states"


def test_hospital_counts_come_from_the_newest_week_and_the_usual_ones_before():
    weeks = pd.date_range("2026-11-14", periods=6, freq="7D")
    raw = pd.DataFrame({"weekendingdate": weeks.strftime("%Y-%m-%dT00:00:00.000"), "jurisdiction": "NY", hospitals.ADMISSIONS: "7.0",
                        hospitals.HOSPITALS: ["80", "82", "84", "86", "10", "40"]})
    before, row = hospitals.summary(raw).to_dict("records")
    assert before["week"] == weeks[-2] and before["hospitals"] == 10 and before["usual"] == 83 and (before["weeks_old"], row["weeks_old"]) == (1, 0)
    assert {k: row[k] for k in ("week", "location", "admissions", "hospitals", "usual")} == {
        "week": weeks[-1], "location": "36", "admissions": 7.0, "hospitals": 40, "usual": 83.0}
    assert hospitals.factors(hospitals.summary(raw), pd.Series({"36": 7.}, name=weeks[-1])).to_dict() == {"36": 83 / 40}   # no beds known
    raw[hospitals.BEDS] = ["800", "820", "840", "860", "100", "750"]                                # the missing hospitals are small
    before, row = hospitals.summary(raw).to_dict("records")
    assert row["beds"] == 750 and row["usual_beds"] == 830
    assert hospitals.factors(hospitals.summary(raw), pd.Series({"36": 7.}, name=weeks[-1])).to_dict() == {"36": 830 / 750}


def test_second_week_is_raised_by_its_own_counts_and_nothing_else_changes():
    weeks = pd.date_range("2025-10-04", periods=8, freq="7D")
    now = pd.DataFrame({"36": [100.] * 8, "06": [300.] * 8, "US": [400.] * 8}, index=weeks)
    counts = pd.DataFrame({"week": weeks[-2], "location": ["36", "06"] * 2, "admissions": [100, 300] * 2, "hospitals": [40, 100, 80, 100],
                           "usual": [80, 100, 100, 100], "weeks_old": [0, 0, 1, 1]})
    f = hospitals.factors(counts, now.iloc[-2], weeks_old=1)
    out = NewestWeek(by_hospitals=True, second_week=True).raise_second_week(now, f)
    assert out.iloc[-2].to_dict() == {"36": 125., "06": 300., "US": 425.}     # its counts one week later, not those of its first release
    assert (out.drop(weeks[-2]) == now.drop(weeks[-2])).all().all() and NewestWeek(by_hospitals=True).raise_second_week(now, f) is now


def test_an_update_after_the_first_pull_request_was_merged_restarts_the_branch():
    gh = FakeGitHub()
    send = lambda content: hub_pr.send(gh, "me/fork", "b", {"f.csv": content}, "t", "")
    assert send(b"1").startswith("opened")
    gh.prs[0]["state"] = "closed"                             # merged by the hub
    assert send(b"1").startswith("already sent") and not gh.restarted
    assert send(b"2").startswith("opened") and gh.restarted == ["b"] and len(gh.prs) == 2
    assert send(b"2").startswith("unchanged") and gh.restarted == ["b"]


def test_newest_er_shares_are_raised_by_their_past_revisions_known_at_the_deadline():
    weeks = pd.date_range("2025-06-07", periods=30, freq="7D")
    releases = {}
    for i in range(3, 30):   # each week is first published 20% (state 36) or 10% (the others) too low, a week later exactly right
        t = pd.DataFrame(0.01, index=weeks[:i + 1], columns=["36", "06", "42", "39", "US"])
        t.iloc[-1] = [0.01 / 1.2] + [0.01 / 1.1] * 4
        releases[weeks[i] + pd.Timedelta(days=4)] = t
    last = max(releases)
    out = er_revisions.corrected(releases, last, last)
    assert 0.0095 < out["36"].iloc[-1] < 0.0101 and out["US"].iloc[-1] == pytest.approx(0.01)
    assert np.allclose(out.iloc[:-1], releases[last].iloc[:-1])          # settled weeks are left alone
    early = weeks[7] + pd.Timedelta(days=4)                              # only 1 settled week known by then: no correction
    assert er_revisions.corrected(releases, early, early).equals(releases[early])
    assert er_revisions.releases_by_age(releases, 1)[weeks[5]][0] == weeks[6] + pd.Timedelta(days=4)


def test_the_er_correction_is_switched_on_and_uses_nothing_later():
    config = load_config()
    assert config["correction"]["er_visits"]
    a, b = (fake_history(k).snapshot(REF, NewestWeek(er_visits=True)).er for k in (1.0, 3.0))
    assert a.equals(b)


def test_er_shares_are_added_without_changing_admissions(monkeypatch):
    monkeypatch.setattr(er_share, "ROUNDS", 15)
    s = HISTORY.snapshot(REF)
    s.er = s.er.copy()
    s.er.loc[s.er.index[-1], "36"] = np.nan                                 # New York has not reported
    t, plain = build(SMALL, s), build(NO_ER, s)
    assert (t[t["target"] == ADMISSIONS].reset_index(drop=True)["value"].astype(int) == plain["value"]).all()
    er = t[t["target"] == ER]
    assert set(er["location"]) == {"06", "42", "39", "US"} and len(er) == 4 * 4 * 23 and er["value"].between(0, 1).all()
    middle = er[(er["output_type_id"] == .5) & (er["horizon"] == 0)].set_index("location")["value"].astype(float)
    assert (middle / s.er.iloc[-1][middle.index]).between(.5, 2).all()


def test_er_share_widening_and_no_look_ahead(monkeypatch):
    monkeypatch.setattr(er_share, "ROUNDS", 15)
    a, b = (er_share.ErShare().forecast(h.snapshot(REF, correction(CONFIG)), (0, 3)) for h in (HISTORY, fake_history(after=3.0)))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    w = er_share.ErShare(widen=[1.5] * 4).forecast(HISTORY.snapshot(REF, correction(CONFIG)), (0, 3))["06"]
    x, y = (np.log(q + er_share.TINY) for q in (a["06"], w))
    assert np.allclose(y - y[:, 11:12], 1.5 * (x - x[:, 11:12]))


def test_a_failed_er_forecast_does_not_stop_the_admissions(monkeypatch):
    def broken(*args):
        raise RuntimeError("no data")
    monkeypatch.setattr(er_share.ErShare, "forecast", broken)
    assert set(build(SMALL, HISTORY.snapshot(REF))["target"]) == {ADMISSIONS}


def other_viruses():
    weeks = pd.date_range("2024-11-09", periods=90, freq="7D")
    wave = pd.DataFrame({k: 100 * s * (1.5 + np.sin(np.arange(90) / 8 + s)) for k, s in (("36", 1), ("06", 2), ("US", 10))}, index=weeks)
    old = pd.DataFrame({str(10 + i): 1.5 + np.sin(np.arange(120) / 8 + i) for i in range(25)}, index=pd.date_range("2015-10-10", periods=120, freq="7D"))
    out = {(v, k): wave * (1 if k == "adm" else 1e-5) for v in network.HUBS if v != data.VIRUS for k in ("adm", "er")}
    return out | {("flu", "history"): old}


@pytest.fixture
def quick_network(monkeypatch):
    pytest.importorskip("torch")
    train = network.Network.train
    def quick(self, *a):
        self.passes_all = self.passes_own = 1
        return train(self, *a)
    monkeypatch.setattr(network.Network, "train", quick)
    monkeypatch.setattr(network, "LEAST", 50)


def with_network(history=None, other=None, **shares):
    h = history or fake_history()
    h.other = other
    snap = h.snapshot(REF, correction(CONFIG))
    return build({**SMALL, "network": {"seeds": 1, **shares}}, snap), snap


ALL = dict(adm_states=0.5, adm_us=0.5, er_states=0.5, er_us=0.5)


def test_network_is_mixed_in_only_where_it_has_a_share(quick_network):
    plain, _ = with_network()
    mixed, snap = with_network(other=other_viruses(), adm_states=0.5)
    assert "network warning" not in snap.cache
    same = (plain["value"].astype(float) == mixed["value"].astype(float)).to_numpy()
    states = ((plain["target"] == ADMISSIONS) & (plain["location"] != "US")).to_numpy()
    assert same[~states].all() and not same[states].all()
    both, _ = with_network(other=other_viruses(), **ALL)
    assert not (plain["value"].astype(float) == both["value"].astype(float))[(plain["target"] == ER)].all()


def test_network_does_not_look_ahead(quick_network):
    a, snap = with_network(other=other_viruses(), **ALL)
    assert "network warning" not in snap.cache
    b, _ = with_network(fake_history(5.0), other_viruses(), **ALL)   # later releases of this virus
    assert a.equals(b)
    late = other_viruses()
    for k, x in late.items():
        if k[1] != "history":
            assert (x.index >= REF - pd.Timedelta(weeks=1)).any()
            x.loc[x.index >= REF - pd.Timedelta(weeks=1)] = np.nan   # later weeks of the others: their level may shift, never the outcomes used
    c, _ = with_network(other=late, **ALL)
    assert len(c) == len(a)


def test_forecast_goes_on_without_the_network():
    plain, _ = with_network()
    table, snap = with_network(other=None, **ALL)
    assert table.equals(plain) and "network warning" in snap.cache
    assert any("without the neural network" in p for p in weekly.problems(SMALL, snap, table))
    assert load_config()["network"]["adm_states"] == 0.5


def test_a_record_of_how_a_forecast_was_made_is_kept(tmp_path, capsys):
    import json
    from localecovid import record
    made, old = tmp_path / "out" / "a" / "new.csv", tmp_path / "out" / "old.csv"
    made.parent.mkdir(parents=True)
    old.write_text("1")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "in.csv").write_text("x")
    try:
        with record.keep(tmp_path / "out", tmp_path / "records", tmp_path / "data", {"share": 0.5}):
            made.write_text("2")
            print(f"CHECK something in {record.ROOT}")
            raise SystemExit(1)   # the record is kept even then, and the job still ends this way
    except SystemExit as e:
        assert e.code == 1
    assert "CHECK something" in capsys.readouterr().out
    assert [f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*.json")] == ["records/a/new.json"]
    kept = json.loads((tmp_path / "records" / "a" / "new.json").read_text(encoding="utf-8"))
    assert kept["settings"] == {"share": 0.5} and kept["printed"] == ["CHECK something in ..."] and set(kept["inputs"]) == {"in.csv"}
    assert kept["forecast_fingerprint"] == record.fingerprint(made) and kept["software"]["numpy"] and kept["code"]["fingerprint"]


def test_trouble_with_the_record_does_not_stop_the_forecast(tmp_path, monkeypatch, capsys):
    from localecovid import record
    monkeypatch.setattr(record, "software", lambda: 1 / 0)
    with record.keep(tmp_path, tmp_path / "records", tmp_path / "none", {}):
        (tmp_path / "new.csv").write_text("2")
    assert (tmp_path / "new.csv").exists() and "CHECK: no record" in capsys.readouterr().out


def test_round_score():
    """A forecast that is right scores better than the baseline, one with too few places is left out, and unknown weeks are not scored."""
    from localecovid import score
    day, places = pd.Timestamp("2026-12-26"), ["01", "02", "04", "05"]
    truth = pd.DataFrame(100.0, index=[day - pd.Timedelta(weeks=1), day], columns=places)
    index = pd.MultiIndex.from_product([places, range(4)])
    table = lambda center: pd.DataFrame(center + np.linspace(-20, 20, len(score.LEVELS)) * np.ones((len(index), 1)), index=index, columns=score.LEVELS)
    got = score.relative({score.BASELINE: table(150), "good": table(100), "few": table(100).loc[["01"]]}, truth, day, places, np.log1p)
    assert list(got.index) == ["good", score.BASELINE] and got["good"] < 0.5 and got[score.BASELINE] == 1


def quantile_table():
    """A made-up forecast for one state and the US, both targets, as it is read from a saved file."""
    from localecovid import paths
    rows = []
    for target, center in ((paths.ADMISSIONS, 500.0), (paths.ER, 0.02)):
        for place in ("06", "US"):
            for h in range(4):
                q = paths.unlog(paths.log(center, target) + (0.1 + 0.05 * h) * paths.Z, target)
                rows += [("2027-01-02", target, h, place, str((pd.Timestamp("2027-01-02") + pd.Timedelta(weeks=h)).date()), "quantile", a, x)
                         for a, x in zip(paths.LEVELS, q)]
    return pd.DataFrame(rows, columns=["reference_date", "target", "horizon", "location", "target_end_date", "output_type", "output_type_id", "value"]).astype(str)


def test_paths_hold_the_forecast_and_the_links():
    """The 200 paths give back the forecast's quantiles, are linked as asked, can be drawn again exactly, and leave the forecast itself alone."""
    from localecovid import paths
    table = quantile_table()
    config = {"paths": {k: [0.9, 0.8, 0.7, 0.9, 0.8, 0.9] for k in ("adm_states", "adm_us", "er_states", "er_us")}}
    full = paths.add(config, table)
    paths.check(full)
    assert full.equals(paths.add(config, table)) and full.iloc[:len(table)].equals(table.astype(object))
    s = full[full["output_type"] == "sample"]
    assert len(s) == 2 * 2 * 4 * 200 and s["output_type_id"].nunique() == 2 * 2 * 200
    x = s[(s["target"] == paths.ADMISSIONS) & (s["location"] == "06")].pivot(index="output_type_id", columns="horizon", values="value").to_numpy(float)
    assert abs(np.quantile(x[:, 0], 0.025) - np.expm1(np.log1p(500) + 0.1 * paths.Z[1])) < 8
    r = np.corrcoef(np.log(x).T)
    assert r[0, 1] > 0.8 and r[0, 1] > r[0, 3] > 0.5
    assert len(paths.add({}, table)) == len(table)   # no [paths] section: nothing is added


def test_path_scores_prefer_the_right_paths():
    from localecovid import paths, score
    rng = np.random.default_rng(0)
    q = paths.unlog(paths.log(500.0, paths.ADMISSIONS) + 0.2 * np.tile(paths.Z, (4, 1)), paths.ADMISSIONS)
    linked, loose = (np.mean([list(paths.scores(paths.draw(q, paths.table(six), paths.ADMISSIONS, rng), y, paths.ADMISSIONS).values())
                              for y in paths.draw(q, paths.table([0.9] * 6), paths.ADMISSIONS, np.random.default_rng(1))[::4]], axis=0) for six in ([0.9] * 6, [0.0] * 6))
    assert (linked < loose).all()
    assert abs(paths.crps(np.array([1.0, 3.0]), 2.0) - 0.5) < 1e-12 and abs(paths.energy(np.array([[1.0], [3.0]]), np.array([2.0])) - 0.5) < 1e-12
    day = pd.Timestamp("2027-01-02")
    truth = pd.DataFrame(500.0, index=pd.date_range(day, periods=4, freq="7D"), columns=["06"])
    good = paths.draw(q, paths.table([0.9] * 6), paths.ADMISSIONS, rng)
    got = score.path_scores({"us": {"06": good}, "far": {"06": good * 3}}, "us", truth, day, 4, ["06"], paths.ADMISSIONS)
    assert (got.loc["us"] == 1).all() and got.loc["far", "whole path"] > 3


def test_forecast_is_sent_without_paths_if_they_fail(capsys):
    content = quantile_table().to_csv(index=False).encode()
    config = {"paths": {"adm_states": [0.5] * 6}}
    assert b",sample," in hub_pr.with_paths(config, content) and hub_pr.with_paths({}, content) == content
    assert hub_pr.with_paths({"paths": {"adm_states": [2.0] * 6}}, content) == content and "WARNING" in capsys.readouterr().out
    assert hub_pr.version(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"   # as git names it
