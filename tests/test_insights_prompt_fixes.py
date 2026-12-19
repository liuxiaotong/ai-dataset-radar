"""Regression tests for insights prompt, date semantics, lab coverage, and docs consistency."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from intel_report import IntelReportGenerator
from main_intel import LAB_CATEGORY_NAMES, _format_hf_item_dates, format_insights_prompt
from trackers.org_tracker import OrgTracker


def test_format_insights_prompt_includes_all_config_watched_org_groups():
    """All 10 watched_orgs groups from config.yaml must be included in prompt and reports."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    config_groups = list(cfg["watched_orgs"].keys())
    assert len(config_groups) == 10

    for group in config_groups:
        assert group in LAB_CATEGORY_NAMES, f"Missing group in LAB_CATEGORY_NAMES: {group}"

    labs = {}
    expected_orgs = {}
    for group in config_groups:
        first_org = next(iter(cfg["watched_orgs"][group].keys()))
        expected_orgs[group] = first_org
        labs[group] = {
            first_org: {
                "datasets": [
                    {
                        "id": f"{first_org}/sample-ds",
                        "downloads": 100,
                        "likes": 5,
                        "created_at": "2026-12-02T00:00:00Z",
                        "last_modified": "2026-12-02T00:00:00Z",
                    }
                ],
                "models": [],
            }
        }
    # Also verify dynamic fallback for an unknown future group
    labs["custom_future_group"] = {
        "future_lab": {
            "datasets": [{"id": "future_lab/ds", "downloads": 10, "likes": 1}],
            "models": [],
        }
    }

    prompt = format_insights_prompt(
        all_datasets=[],
        blog_activity=[],
        github_activity=[],
        papers=[],
        datasets_by_type={},
        lab_activity={"labs": labs},
        period={"start": "2026-11-28", "end": "2026-12-05"},
    )
    for group, org in expected_orgs.items():
        assert f"{org}/sample-ds" in prompt, f"Group {group} ({org}) dropped from insights prompt"
    assert "future_lab/ds" in prompt

    gen = IntelReportGenerator(config={})
    md_report = gen.generate(
        lab_activity={"labs": labs},
        vendor_activity={"vendors": {}},
        datasets_by_type={},
        papers=[],
    )
    console_summary = gen.generate_console_summary(
        lab_activity={"labs": labs},
        vendor_activity={"vendors": {}},
        datasets_by_type={},
    )
    for group, org in expected_orgs.items():
        assert org in console_summary, f"Group {group} ({org}) dropped from console summary"
        assert org.replace("_", " ").title() in md_report, f"Group {group} ({org}) dropped from markdown report"
    assert "future_lab" in console_summary


def test_hf_date_semantics_distinguish_created_and_last_modified():
    """Old datasets touched by lastModified must be explicitly labeled as historical updates."""
    old_item = {
        "id": "nvidia/OCR-Synthetic-Multilingual-v2",
        "created_at": "2026-11-12T10:00:00Z",
        "last_modified": "2026-11-26T15:00:00Z",
    }
    new_item = {
        "id": "nvidia/Nemotron-Parse-Blog-Assets",
        "created_at": "2026-11-26T09:00:00Z",
        "last_modified": "2026-11-26T09:00:00Z",
    }

    old_str = _format_hf_item_dates(old_item, window_start="2026-11-21")
    new_str = _format_hf_item_dates(new_item, window_start="2026-11-21")

    assert "创建 2026-11-12" in old_str
    assert "本期更新 2026-11-26" in old_str
    assert "历史条目更新" in old_str
    assert "发布 2026-11-26" in new_str
    assert "历史条目更新" not in new_str

    prompt = format_insights_prompt(
        all_datasets=[],
        blog_activity=[],
        github_activity=[],
        papers=[],
        datasets_by_type={},
        lab_activity={
            "labs": {
                "research_labs": {
                    "nvidia": {"datasets": [old_item, new_item], "models": []}
                }
            }
        },
        period={"start": "2026-11-21", "end": "2026-11-28"},
    )
    assert "本期统计窗口：2026-11-21 至 2026-11-28" in prompt
    assert "历史条目更新" in prompt
    assert "不得当作本期新发布写进标题或 P0 头条" in prompt


def test_org_tracker_populates_activity_type():
    tracker = OrgTracker({})
    cutoff = datetime(2026, 11, 21)

    old_ds = {"createdAt": "2026-11-12T00:00:00Z", "lastModified": "2026-11-26T00:00:00Z"}
    new_ds = {"createdAt": "2026-11-25T00:00:00Z", "lastModified": "2026-11-26T00:00:00Z"}

    tracker._populate_item_timestamps(old_ds, cutoff)
    tracker._populate_item_timestamps(new_ds, cutoff)

    assert old_ds["activity_type"] == "updated"
    assert new_ds["activity_type"] == "new"


def test_prompts_use_public_audience_tone_without_internal_memo_framing():
    prompt = format_insights_prompt(
        all_datasets=[],
        blog_activity=[],
        github_activity=[],
        papers=[],
        datasets_by_type={},
    )
    assert "读者是一家数据服务公司的管理层" not in prompt
    assert "针对数据服务公司" not in prompt
    assert "AI 实验室、投资人与潜在员工" in prompt

    pipeline_md = (ROOT / "pipeline-CLAUDE.md").read_text(encoding="utf-8")
    assert "对数据行业和集识光年的影响分析" not in pipeline_md
    assert "面向公开读者" in pipeline_md


def test_docs_match_config_and_implementation():
    for rel in ("README.md", "README.zh-CN.md", "docs/landing-en.md", "docs/landing-zh.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "knowlyr-radar" not in text, rel
        assert "github.com/liuxiaotong/knowlyr-crew" not in text, rel
        assert "github.com/liuxiaotong/knowlyr-id" not in text, rel
        assert "Papers with Code" not in text, rel
        assert "125 X" not in text and "125 账户" not in text and "125 accounts" not in text, rel
        assert "126 X" not in text and "126 账户" not in text and "126 accounts" not in text, rel
        assert "95" in text and "51" in text and "76" in text and "319+" in text, rel
        assert "Every Eval Ever" in text and "ARC Prize" in text, rel
        assert "ai-dataset-radar" in text, rel
        assert "workflows/ci.yml" not in text, rel
        assert "daily.yml" not in text, rel
        assert "A(d) =" not in text and "Anomaly Scoring Function" not in text and "异常评分函数" not in text, rel
