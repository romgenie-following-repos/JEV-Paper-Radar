import gzip
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from paper_radar.calibrate import calibrate, format_report
from paper_radar.jev import JevError, MockBackend
from paper_radar.models import Paper
from paper_radar.notify import send_all
from paper_radar.pipeline import rebuild_site, run
from paper_radar.scoring import Decision
from paper_radar.store import Store
from paper_radar.summarize import summarize_top

DAY = date(2026, 9, 22)
DEMO = Path(__file__).resolve().parents[1] / "paper_radar" / "demo" / "arxiv_demo.xml"


def quiet(_):
    pass


def test_end_to_end_mock_and_same_day_replay(config):
    result = run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    counts = result.counts()
    assert result.judged == 44 and result.failed == 0
    assert counts["must_read"] >= 3 and counts["excluded"] == 1
    site = config.site_path
    for name in ("index.html", "2026-09-22.html", "archive.html", "feed.xml", ".nojekyll"):
        assert (site / name).exists(), name
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "Offline demo" in page and "TraceGrade" in page
    feed = ET.fromstring((site / "feed.xml").read_text(encoding="utf-8"))
    titles = [i.findtext("title") for i in feed.iter("item")]
    assert len(titles) == counts["must_read"] + counts["maybe"]
    assert any(t.startswith("★ ") for t in titles)

    data = config.data_path / "decisions"
    shown = [json.loads(line) for line in (data / "2026-09-22.jsonl").open(encoding="utf-8")]
    rest = [json.loads(line) for line in gzip.open(data / "2026-09-22.rest.jsonl.gz", "rt")]
    assert {r["band"] for r in shown} <= {"must_read", "maybe"}
    assert all("abstract" not in r["paper"] for r in rest)
    store = Store(config.data_path)
    run_log = store.load_runs()
    assert run_log[-1]["judged"] == 44 and run_log[-1]["backend"] == "mock"

    again = run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    assert again.judged == 0
    persisted = store.load_decisions(DAY.isoformat())
    assert len(persisted) == 44
    assert {d.paper.id for d in persisted} == {d.paper.id for d in result.decisions}


def test_store_persists_full_and_compact_decisions_from_an_iterator(tmp_path):
    store = Store(tmp_path)
    paper = Paper(id="fixture:shortlist", source="arxiv", title="Fixture paper",
                  abstract="Fixture abstract", url="https://example.invalid/paper")
    shortlist = Decision(paper=paper, relevance=0.9, band="must_read", interests={}, exclusions={})
    excluded = Decision(paper=replace(paper, id="fixture:excluded"), relevance=0.1,
                        band="excluded", interests={}, exclusions={})
    day = DAY.isoformat()
    store.write_decisions(day, iter((shortlist, excluded)))
    persisted = {d.paper.id: (d.band, d.paper.abstract) for d in store.load_decisions(day)}
    assert persisted == {
        "fixture:shortlist": ("must_read", "Fixture abstract"),
        "fixture:excluded": ("excluded", ""),
    }
    assert store.seen_ids(DAY, 1) == set(persisted)


def test_rebuild_rss_keeps_valid_text_when_metadata_contains_control_characters(config):
    paper = Paper(
        id="fixture:rss",
        source="arxiv",
        title="Résumé &\fnotes",
        abstract="Measurements\vper second\nEach result is < 3.",
        url="https://example.invalid/paper?section=1&format=full",
    )
    decision = Decision(paper=paper, relevance=0.9, band="must_read", interests={}, exclusions={})
    store = Store(config.data_path)
    store.write_decisions(DAY.isoformat(), [decision])

    rebuild_site(config, store)

    feed = ET.parse(config.site_path / "feed.xml")
    (item,) = list(feed.iter("item"))
    assert item.findtext("title") == "★ Résumé & notes"
    assert item.findtext("link") == paper.url
    assert "Measurements per second\nEach result is &lt; 3." in item.findtext("description")
    assert store.load_decisions(DAY.isoformat())[0].paper.abstract == paper.abstract


def test_rebuild_includes_logged_days_and_ignores_stray_files(config):
    config = replace(config, output=replace(config.output, feed_days=1))
    store = Store(config.data_path)
    paper = Paper(id="fixture:archive", source="arxiv", title="Latest stored paper",
                  abstract="Fixture abstract", url="https://example.invalid/archive")
    show = Decision(paper=paper, relevance=0.9, band="must_read", interests={}, exclusions={})
    rest = Decision(paper=replace(paper, id="fixture:rest"), relevance=0.1,
                    band="excluded", interests={}, exclusions={})
    store.write_decisions("2026-09-21", [rest])
    store.write_decisions(DAY.isoformat(), [show])
    (store.decisions_dir / "2030-01-01.jsonl.bak").touch()
    (store.decisions_dir / "2031-02-29.jsonl").touch()
    (store.decisions_dir / "2032-01-01.jsonl").mkdir()
    (store.decisions_dir / f"{DAY.isoformat()}.rest.jsonl.gz").mkdir()

    quiet_day = "2026-09-23"
    store.append_run({"day": quiet_day, "source_failures": [{"source": "arXiv fixture", "error": "Missing feed"}]})
    store.append_run({"day": "2031-02-29"})
    store.append_run({"day": "20320101"})

    days = rebuild_site(config, store)

    assert days == ["2026-09-21", DAY.isoformat(), quiet_day]
    index = (config.site_path / "index.html").read_text(encoding="utf-8")
    assert "arXiv fixture did not answer" in index
    assert index == (config.site_path / f"{quiet_day}.html").read_text(encoding="utf-8")
    archive = (config.site_path / "archive.html").read_text(encoding="utf-8")
    assert "2026-09-21.html" in archive and f"{quiet_day}.html" in archive
    assert "2030-01-01" not in archive and "2031-02-29" not in archive
    feed = ET.parse(config.site_path / "feed.xml")
    assert [item.findtext("guid") for item in feed.iter("item")] == [paper.id]


def test_dry_run_calls_nothing(config):
    class Exploding(MockBackend):
        def decide(self, state, questions):
            raise AssertionError("should not be called")

    result = run(config, Exploding(), today=DAY, dry_run=True, notify=False, log=quiet)
    assert result.fetched == 44 and result.judged == 0


def test_limit(config):
    assert run(config, MockBackend(), today=DAY, limit=5, notify=False, log=quiet).judged == 5


def test_fatal_error_aborts(config):
    class Unauthorized(MockBackend):
        name = "typesafe"

        def decide(self, state, questions):
            raise JevError("typesafe HTTP 401: bad key", fatal=True, status=401)

    with pytest.raises(JevError, match="401"):
        run(config, Unauthorized(), today=DAY, notify=False, log=quiet)
    assert Store(config.data_path).days() == []


def test_transient_failures_are_retried_next_run(config):
    class Flaky(MockBackend):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def decide(self, state, questions):
            self.calls += 1
            if "TraceGrade" in state["title"]:
                raise JevError("timeout")
            return super().decide(state, questions)

    first = run(config, Flaky(), today=DAY, notify=False, log=quiet)
    assert first.failed == 1 and first.judged == 43
    second = run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    assert second.judged == 1


def test_notifications_deliver_per_channel_and_isolate_failures(config):
    paper = Paper(id="fixture:digest", source="arxiv", title="Fixture & notes",
                  url="https://example.invalid/paper", abstract="Fixture abstract")
    decision = Decision(paper=paper, relevance=0.9, band="must_read", interests={}, exclusions={},
                        summary="A" * 2_200)
    slack_url = "https://example.invalid/slack/fixture-private-token"
    discord_url = "https://example.invalid/discord"
    telegram_url = "https://api.telegram.org/botfixture/sendMessage"
    env = {"SLACK_WEBHOOK_URL": slack_url, "DISCORD_WEBHOOK_URL": discord_url,
           "TELEGRAM_BOT_TOKEN": "fixture", "TELEGRAM_CHAT_ID": "42"}
    posts = {}
    failed_url = None

    def poster(url, payload):
        if url == failed_url:
            raise OSError(f"delivery failed for {url}")
        posts[url] = payload

    assert send_all(config, DAY.isoformat(), [decision], env=env, poster=poster, log=quiet) == [
        "slack", "discord", "telegram",
    ]
    assert f"<{paper.url}|Fixture & notes>" in posts[slack_url]["text"]
    assert "1 shortlisted" in posts[slack_url]["text"]
    assert len(posts[discord_url]["content"]) == 1990
    assert posts[telegram_url]["chat_id"] == "42"
    assert posts[telegram_url]["parse_mode"] == "HTML"
    assert "Fixture &amp; notes" in posts[telegram_url]["text"]

    logs = []
    posts.clear()
    failed_url = slack_url
    assert send_all(config, DAY.isoformat(), [decision], env=env, poster=poster, log=logs.append) == [
        "discord", "telegram",
    ]
    assert set(posts) == {discord_url, telegram_url}
    assert logs == ["  ! slack notification failed (OSError)"]
    assert send_all(config, DAY.isoformat(), [decision], env={}, poster=poster, log=quiet) == []


def test_long_telegram_digest_falls_back_to_plain_text(config):
    paper = Paper(id="fixture:long-digest", source="arxiv", title="Fixture <notes> & " + "A" * 4_100,
                  url="https://example.invalid/paper", abstract="Fixture abstract")
    decision = Decision(paper=paper, relevance=0.9, band="must_read", interests={}, exclusions={})
    posts = []

    sent = send_all(config, DAY.isoformat(), [decision],
                    env={"TELEGRAM_BOT_TOKEN": "fixture", "TELEGRAM_CHAT_ID": "42"},
                    poster=lambda _, payload: posts.append(payload), log=quiet)

    assert sent == ["telegram"]
    (payload,) = posts
    assert len(payload["text"]) == 4_000
    assert "Fixture <notes> & " in payload["text"]
    assert "parse_mode" not in payload
    assert payload["disable_web_page_preview"] is True


def test_summaries_cascade(tmp_path):
    from .conftest import make_config

    config = make_config(tmp_path, summaries={"enabled": True, "model": "some-llm", "language": "Traditional Chinese", "top_k": 2})
    result = run(config, MockBackend(), today=DAY, notify=False, log=quiet, env={})  # no key -> skipped
    assert all(d.summary is None for d in result.decisions)
    calls = []

    def poster(url, payload, **kw):
        calls.append((url, payload, kw))
        return {"choices": [{"message": {"content": "一句話摘要。"}}]}

    n = summarize_top(config.summaries, result.decisions, env={"LLM_API_KEY": "k"}, poster=poster, log=quiet)
    assert n == 2 and calls[0][0] == "https://api.openai.com/v1/chat/completions"
    assert "Traditional Chinese" in calls[0][1]["messages"][0]["content"]
    assert calls[0][2]["headers"]["Authorization"] == "Bearer k"


def test_rebuild_without_runs(config):
    rebuild_site(config, Store(config.data_path))
    assert "No runs yet" in (config.site_path / "index.html").read_text(encoding="utf-8")


def test_calibrate_suggests_thresholds():
    relevance = {f"p{i}": i / 100 for i in range(100)}
    labels = {f"p{i}": i >= 70 for i in range(100)}
    report = calibrate(relevance, labels, target_precision=0.95, target_recall=0.9)
    assert report.n == 100 and report.positives == 30
    assert report.suggested_must_read == pytest.approx(0.7)
    assert report.suggested_maybe == pytest.approx(0.7)
    text = format_report(report, 0.95, 0.9)
    assert "Brier" in text and "Suggested must_read" in text


def test_calibrate_small_sample_warns():
    report = calibrate({"a": 0.9}, {"a": True, "missing": False})
    assert any("rough" in w for w in report.warnings) and any("no stored decision" in w for w in report.warnings)


def test_quiet_day_still_builds_site(tmp_path):
    from .conftest import make_config

    empty = tmp_path / "empty.xml"
    empty.write_text('<rss version="2.0"><channel></channel></rss>', encoding="utf-8")
    config = make_config(tmp_path, sources=[{"type": "arxiv", "file": str(empty)}])
    result = run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    assert result.judged == 0
    index = (config.site_path / "index.html").read_text(encoding="utf-8")
    assert f"<h1>{DAY.isoformat()}</h1>" in index
    # data/ and a run record must exist so the workflow's `git add data` step works
    runs = Store(config.data_path).load_runs()
    assert runs[-1]["judged"] == 0 and runs[-1]["fetched"] == 0
    assert (config.data_path / "runs.jsonl").exists()


def test_untrusted_links_are_neutralized(config):
    from paper_radar.render import day_stats, render_day

    evil = Decision(paper=Paper(id="rss:x", source="rss", title="<script>alert(1)</script>", abstract="a",
                                url="javascript:alert(1)"), relevance=0.9, band="must_read", interests={"agent_eval": 0.9}, exclusions={})
    page = render_day(config, "2026-09-22", [evil], day_stats("2026-09-22", [evil], []))
    assert "javascript:" not in page and "<script>alert" not in page


def test_vote_links_appear_only_when_configured(tmp_path):
    from urllib.parse import unquote

    from .conftest import make_config

    config = make_config(tmp_path, output={"feedback_repo": "Eliot5566/JEV-Paper-Radar"})
    run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    page = (config.site_path / "index.html").read_text(encoding="utf-8")
    assert "issues/new?title=" in page and "👍" in page and "👎" in page
    assert unquote(page.split("issues/new?title=")[1].split('"')[0]).startswith("radar-label: arxiv:2609.9")

    plain = make_config(tmp_path / "plain")
    run(plain, MockBackend(), today=DAY, notify=False, log=quiet)
    assert "issues/new" not in (plain.site_path / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("token", "close", "closed_numbers"),
    [("fixture-token", True, [1, 2]), ("", True, []), ("fixture-token", False, [])],
    ids=["authorized-close", "no-token", "close-disabled"],
)
def test_harvest_records_labels_and_honors_each_close_gate(config, token, close, closed_numbers):
    from paper_radar.feedback import harvest

    issues = [
        {"number": 1, "title": "radar-label: 2609.99001 yes", "created_at": "2026-09-23T01:00:00Z"},
        {"number": 2, "title": "radar-label: arxiv:2609.99007 NO", "created_at": "2026-09-23T02:00:00Z"},
        {"number": 3, "title": "Feature request: add a source"},
        {"number": 4, "title": "radar-label: 2609.99002 yes", "pull_request": {}},
    ]
    repo_url = "https://api.github.com/repos/owner/name"
    patched = []

    def fetch(url, headers):
        assert url == f"{repo_url}/issues?state=open&per_page=100"
        assert headers.get("Authorization") == (f"Bearer {token}" if token else None)
        return issues

    store = Store(config.data_path)
    result = harvest("owner/name", store, token=token, close=close, fetch=fetch,
                     patch=lambda url, payload, headers: patched.append((url, payload)), log=quiet)

    assert result.recorded == 2 and result.closed == len(closed_numbers) and result.ignored == 1
    assert result.errors == []
    assert store.load_labels() == {"arxiv:2609.99001": True, "arxiv:2609.99007": False}
    assert patched == [(f"{repo_url}/issues/{number}", {"state": "closed", "state_reason": "completed"})
                       for number in closed_numbers]


def test_harvest_rejects_bad_repo(config):
    from paper_radar.feedback import harvest

    with pytest.raises(ValueError, match="owner/name"):
        harvest("not-a-repo", Store(config.data_path), fetch=lambda url, h: [], log=quiet)


def test_custom_tagline(tmp_path):
    from .conftest import make_config

    config = make_config(tmp_path, output={"tagline": "Today's standouts across AI."})
    run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    page = (config.site_path / "index.html").read_text(encoding="utf-8")
    assert "Today&#x27;s standouts across AI." in page and "against your interests" not in page


def test_directory_lists_every_radar_with_its_own_numbers(tmp_path, capsys):
    """The directory page is what a visitor lands on, so an empty or wrong one is a
    silent failure of the whole public-feeds idea."""
    from paper_radar.cli import main

    live = tmp_path / "live.toml"
    live.write_text(
        f'[jev]\nbackend = "mock"\n'
        f'[[sources]]\ntype = "arxiv"\nfile = "{DEMO.as_posix()}"\n'
        '[[interests]]\nid = "agent_eval"\ntext = "Benchmarks for evaluating LLM agents"\n'
        f'[output]\nsite_dir = "{(tmp_path / "site" / "live").as_posix()}"\n'
        f'data_dir = "{(tmp_path / "data" / "live").as_posix()}"\n'
        'tagline = "Live feed tagline."\n',
        encoding="utf-8",
    )
    empty = tmp_path / "empty.toml"
    empty.write_text(
        f'[radar]\ntitle = "Never Run"\n[jev]\nbackend = "mock"\n'
        f'[[sources]]\ntype = "arxiv"\nfile = "{DEMO.as_posix()}"\n'
        '[[interests]]\nid = "x"\ntext = "y"\n'
        f'[output]\nsite_dir = "{(tmp_path / "site" / "empty").as_posix()}"\n'
        f'data_dir = "{(tmp_path / "data" / "empty").as_posix()}"\n',
        encoding="utf-8",
    )
    assert main(["run", "-c", str(live), "--date", "2026-09-22", "--no-notify"]) == 0

    out = tmp_path / "index.html"
    assert main(["directory", "--out", str(out), str(live), str(empty)]) == 0
    page = out.read_text(encoding="utf-8")

    assert "Live feed tagline." in page and "Never Run" in page
    assert "worth opening" in page and "No run recorded yet." in page   # both states render
    assert 'href="./live/"' in page and 'href="./live/feed.xml"' in page
    assert "TraceGrade" in page          # a real pick from today, not a placeholder
    assert "Fork it" in page             # the page has to convert readers into users
    assert "wrote" in capsys.readouterr().out


def test_base_dir_override_puts_output_where_it_is_published(tmp_path):
    """A config in a subfolder resolves site_dir against that subfolder, which silently
    publishes nothing. This cost a day of six radars writing into radars/site/."""
    from paper_radar.cli import main

    folder = tmp_path / "radars"
    folder.mkdir()
    (folder / "x.toml").write_text(
        f'[jev]\nbackend = "mock"\n'
        f'[[sources]]\ntype = "arxiv"\nfile = "{DEMO.as_posix()}"\n'
        '[[interests]]\nid = "agent_eval"\ntext = "Benchmarks for evaluating LLM agents"\n'
        '[output]\nsite_dir = "site/out"\ndata_dir = "data/out"\n',
        encoding="utf-8",
    )
    # without the override, everything lands next to the config
    assert main(["run", "-c", str(folder / "x.toml"), "--date", "2026-09-22", "--no-notify"]) == 0
    assert (folder / "site" / "out" / "index.html").exists()
    assert not (tmp_path / "site" / "out" / "index.html").exists()

    # with it, output lands where the publisher looks
    assert main(["run", "-c", str(folder / "x.toml"), "--date", "2026-09-23",
                 "--base-dir", str(tmp_path), "--no-notify"]) == 0
    assert (tmp_path / "site" / "out" / "index.html").exists()

    out = tmp_path / "index.html"
    assert main(["directory", "--out", str(out), "--base-dir", str(tmp_path), str(folder / "x.toml")]) == 0
    assert "worth opening" in out.read_text(encoding="utf-8")


def test_directory_reports_each_latest_day_with_its_recorded_totals(tmp_path, capsys):
    from paper_radar.cli import main

    cfg = tmp_path / "r.toml"
    cfg.write_text(
        f'[jev]\nbackend = "mock"\n'
        f'[[sources]]\ntype = "arxiv"\nfile = "{DEMO.as_posix()}"\n'
        '[[interests]]\nid = "agent_eval"\ntext = "Benchmarks for evaluating LLM agents"\n'
        f'[output]\nsite_dir = "{(tmp_path / "s").as_posix()}"\ndata_dir = "{(tmp_path / "d").as_posix()}"\n',
        encoding="utf-8",
    )
    assert main(["run", "-c", str(cfg), "--date", "2026-09-22", "--no-notify"]) == 0
    # a second run the same day judges nothing; the card must still say 44 were read
    assert main(["run", "-c", str(cfg), "--date", "2026-09-22", "--no-notify"]) == 0

    out = tmp_path / "index.html"
    assert main(["directory", "--out", str(out), str(cfg)]) == 0
    assert "<b>44</b> read" in out.read_text(encoding="utf-8")

    # A following date with a completely unavailable source still has a run record.
    cfg.write_text(cfg.read_text(encoding="utf-8").replace(DEMO.as_posix(), "missing.xml"), encoding="utf-8")
    assert main(["run", "-c", str(cfg), "--date", "2026-09-23", "--no-notify"]) == 0
    assert main(["directory", "--out", str(out), str(cfg)]) == 0
    directory = out.read_text(encoding="utf-8")
    assert "<b>0</b> read" in directory and "2026-09-23" in directory
    assert "arxiv did not answer" in directory
    assert "1 with a run recorded" in capsys.readouterr().out


def test_a_source_that_is_down_is_named_on_the_page(tmp_path):
    """A dead source looks exactly like a strict filter unless the page says otherwise.

    The real case: bioRxiv answered 200 with an empty body for a day, the neuroscience
    radar published "1 paper read -> 1 must-read", and nothing on the page explained it.
    """
    from .conftest import make_config

    config = make_config(
        tmp_path,
        sources=[
            {"type": "arxiv", "file": str(DEMO)},
            {"type": "biorxiv", "name": "biorxiv", "file": "gone.json"},
        ],
    )
    result = run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    assert result.judged == 44  # the working source still runs

    store = Store(config.data_path)
    assert [f["source"] for f in store.load_runs()[-1]["source_failures"]] == ["biorxiv"]

    page = (config.site_path / f"{DAY.isoformat()}.html").read_text(encoding="utf-8")
    assert "biorxiv did not answer" in page

    # The banner comes from the run record, not from this process, so it has to survive
    # a rebuild — that is how every page on the site is actually produced.
    rebuild_site(config, store)
    assert "biorxiv did not answer" in (config.site_path / f"{DAY.isoformat()}.html").read_text(encoding="utf-8")


def test_a_healthy_run_has_no_warning_banner(config):
    run(config, MockBackend(), today=DAY, notify=False, log=quiet)
    page = (config.site_path / f"{DAY.isoformat()}.html").read_text(encoding="utf-8")
    assert "did not answer" not in page


def test_directory_card_flags_a_radar_whose_source_was_down():
    from paper_radar.render import render_directory

    page = render_directory(
        [
            {"title": "Neuroscience Radar", "tagline": "t", "url": "./neuro/", "feed": "./neuro/feed.xml",
             "day": "2026-09-25", "judged": 1, "shortlisted": 1, "must_read": 1, "cost": 0.0,
             "top": [], "source_failures": ["biorxiv"]},
            {"title": "AI Radar", "tagline": "t", "url": "./ai/", "feed": "./ai/feed.xml",
             "day": "2026-09-25", "judged": 312, "shortlisted": 40, "must_read": 28, "cost": 0.01, "top": []},
        ]
    )
    assert "biorxiv did not answer" in page
    assert page.count("did not answer") == 1  # the healthy radar stays clean


def test_site_dir_override_publishes_elsewhere(tmp_path):
    """The Pages root of this repo is the public directory, so the personal radar has to
    be publishable somewhere else without editing the config a fork inherits."""
    from paper_radar.cli import main

    cfg = tmp_path / "radar.toml"
    cfg.write_text(
        f'[jev]\nbackend = "mock"\n'
        f'[[sources]]\ntype = "arxiv"\nfile = "{DEMO.as_posix()}"\n'
        '[[interests]]\nid = "agent_eval"\ntext = "Benchmarks for evaluating LLM agents"\n'
        '[output]\nsite_dir = "site"\ndata_dir = "data"\n',
        encoding="utf-8",
    )
    assert main(["run", "-c", str(cfg), "--site-dir", "site/mine", "--date", "2026-09-22", "--no-notify"]) == 0
    assert (tmp_path / "site" / "mine" / "index.html").exists()
    assert not (tmp_path / "site" / "index.html").exists()
