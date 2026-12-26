"""Regression tests for insights system fixes (data sources, quality gates, and automation)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import analyze_insights  # noqa: E402
import insights_verifier  # noqa: E402
import publish_pr_policy  # noqa: E402
import verify_insights  # noqa: E402
from main_intel import (  # noqa: E402
    _annotate_dataset_and_model_metadata,
    _merge_dedup_papers,
    fetch_dataset_readmes,
    format_insights_prompt,
)
from scrapers.arxiv import ArxivScraper  # noqa: E402
from scrapers.hf_papers import HFPapersScraper  # noqa: E402
from scrapers.huggingface import HuggingFaceScraper  # noqa: E402
from scrapers.modelscope import ModelScopeScraper  # noqa: E402
from trackers.github_tracker import GitHubTracker  # noqa: E402


# ── 1. Data source blind spots ────────────────────────────────────────


def test_github_tracker_loads_all_seven_configured_org_groups():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    tracker = GitHubTracker(cfg)

    orgs_cfg = cfg["github"]["orgs"]
    expected_vendors = set(orgs_cfg["data_vendors"]) | set(orgs_cfg["data_vendors_extended"])
    expected_labs = (
        set(orgs_cfg["ai_labs"])
        | set(orgs_cfg["china_labs"])
        | set(orgs_cfg["global_tech"])
        | set(orgs_cfg["robotics"])
        | set(orgs_cfg["research_extended"])
    )

    assert set(tracker.vendor_orgs) == expected_vendors
    assert set(tracker.lab_orgs) == expected_labs
    for org in ("QwenLM", "deepseek-ai", "zai-org", "apple", "Physical-Intelligence", "OpenBMB", "Toloka", "surge-ai"):
        assert org in tracker.vendor_orgs or org in tracker.lab_orgs
    assert len(set(tracker.vendor_orgs) | set(tracker.lab_orgs)) >= 50


def test_config_hf_orgs_fixed_and_verified_orgs_present():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    watched_orgs = cfg["watched_orgs"]
    watched_vendors = cfg["watched_vendors"]

    assert len(watched_orgs) == 10
    assert "google" in watched_orgs["frontier_labs"]
    assert "deepmind" in watched_orgs["frontier_labs"]
    assert "google_deepmind" not in watched_orgs["frontier_labs"]

    assert watched_vendors["premium"]["scale_ai"]["hf_ids"] == ["ScaleAI"]
    assert watched_vendors["premium"]["mercor"]["hf_ids"] == ["mercor"]
    assert watched_orgs["china_opensource"]["zhipu_glm"]["hf_ids"] == ["zai-org"]
    assert watched_orgs["china_closedsource"]["tencent_hunyuan"]["hf_ids"] == ["tencent"]
    assert watched_orgs["china_closedsource"]["baidu_ernie"]["hf_ids"] == ["baidu"]
    assert watched_orgs["china_closedsource"]["moonshot_kimi"]["hf_ids"] == ["moonshotai"]
    assert "ByteDance-Seed" in watched_orgs["china_closedsource"]["bytedance_doubao"]["hf_ids"]
    assert watched_orgs["china_opensource"]["inclusion_ai"]["hf_ids"] == ["inclusionAI"]
    assert "lmarena-ai" in watched_orgs["research_labs"]["lmsys"]["hf_ids"]
    assert "HuggingFaceM4" in watched_orgs["research_labs"]["huggingface"]["hf_ids"]
    assert "HuggingFaceTB" in watched_orgs["research_labs"]["huggingface"]["hf_ids"]
    assert cfg["sources"]["hf_papers"]["enabled"] is True
    assert cfg["sources"]["hf_papers"]["days"] == 7


@pytest.mark.asyncio
async def test_arxiv_scraper_reads_cs_cv_and_cs_ro_from_config():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    mock_http = MagicMock()
    captured = {}

    async def fake_get_text(url):
        captured["url"] = url
        return """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2612.16947v1</id>
            <title>Robot Manipulation Dataset</title>
            <summary>We release a new robot learning manipulation dataset.</summary>
            <published>2026-12-10T00:00:00Z</published>
            <author>
              <name>Alice Smith</name>
              <arxiv:affiliation>Stanford University</arxiv:affiliation>
            </author>
            <category term="cs.RO"/>
          </entry>
        </feed>"""

    mock_http.get_text = AsyncMock(side_effect=fake_get_text)
    scraper = ArxivScraper(limit=10, config=cfg, http_client=mock_http)

    assert "cs.CV" in scraper.categories
    assert "cs.RO" in scraper.categories
    assert any("robot learning" in t for t in scraper.search_terms)

    papers = await scraper.fetch()
    assert "cat%3Acs.CV" in captured["url"]
    assert "cat%3Acs.RO" in captured["url"]
    assert len(papers) == 1
    assert papers[0]["arxiv_id"] == "2612.16947"
    assert papers[0]["affiliations"] == ["Stanford University"]


@pytest.mark.asyncio
async def test_hf_papers_scraper_fetches_configured_seven_days_and_keeps_org():
    mock_http = MagicMock()
    seen_dates = []

    async def fake_get_json(url, params=None):
        day = (params or {}).get("date", "none")
        seen_dates.append(day)
        idx = len(seen_dates)
        return [
            {
                "paper": {
                    "id": f"2612.1000{idx}",
                    "title": f"Dataset Paper {day}",
                    "summary": "We release a new evaluation benchmark dataset.",
                    "authors": [{"name": "Jane Doe"}],
                    "publishedAt": f"{day}T08:00:00.000Z" if day != "none" else "2026-12-15T08:00:00.000Z",
                    "upvotes": idx * 5,
                },
                "organization": {"name": "TestLab", "fullname": "Test AI Lab"},
                "numComments": 1,
            }
        ]

    mock_http.get_json = AsyncMock(side_effect=fake_get_json)
    scraper = HFPapersScraper(limit=20, days=7, http_client=mock_http)
    papers = await scraper.fetch(end_date="2026-12-15")

    assert len(seen_dates) == 7
    assert "2026-12-15" in seen_dates
    assert "2026-12-09" in seen_dates
    assert len(papers) == 7
    assert all(p["organization"] == "Test AI Lab" for p in papers)
    assert all(p["affiliations"] == ["Test AI Lab"] for p in papers)
    assert all(p["abstract"] == p["summary"] for p in papers)


@pytest.mark.asyncio
async def test_modelscope_scraper_parses_current_list_data_and_unix_timestamps():
    now_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    recent_create_dt = now_utc - timedelta(days=4)
    recent_update_dt = now_utc - timedelta(days=3)
    recent_modified_dt = now_utc - timedelta(days=1)

    mock_http = MagicMock()
    mock_http.get_json = AsyncMock(
        return_value={
            "Code": 200,
            "Success": True,
            "Data": [
                {
                    "Name": "New-Bench-2026",
                    "Owner": "BAAI",
                    "Namespace": "BAAI",
                    "Downloads": 1234,
                    "Likes": 15,
                    "GmtCreate": int(recent_create_dt.timestamp()),
                    "LastUpdatedTime": int(recent_update_dt.timestamp()),
                    "GmtModified": int(recent_modified_dt.timestamp()),
                    "Description": None,
                    "ChineseName": "中文评测基准",
                    "License": "MIT",
                    "Tags": [
                        {"domain": "task_categories", "task": "visual-question-answering", "label": "10k"},
                        {"domain": "pretty_name", "task": "New-Bench-2026"},
                    ],
                },
                {
                    "Name": "Old-Untouched",
                    "Owner": "BAAI",
                    "Namespace": "BAAI",
                    "Downloads": 5000,
                    "Likes": 5,
                    "GmtCreate": 1712738379,  # 2024-04-10
                    "LastUpdatedTime": 1732191992,  # 2024-11-21
                    "GmtModified": int(recent_modified_dt.timestamp()),  # bumped by backend stat sync
                    "Description": "Old dataset",
                    "Tags": [],
                },
            ],
        }
    )

    scraper = ModelScopeScraper(config={"watch_orgs": ["BAAI"]}, http_client=mock_http)
    all_items = await scraper.fetch(days=None)
    assert len(all_items) == 2
    assert all_items[0]["id"] == "BAAI/New-Bench-2026"
    assert all_items[0]["description"] == "中文评测基准"
    assert all_items[0]["tags"] == ["visual-question-answering"]
    assert all_items[0]["last_modified"].startswith(recent_update_dt.strftime("%Y-%m-%d"))
    # Old dataset uses LastUpdatedTime (2024-11-21), not backend-bumped GmtModified
    assert all_items[1]["last_modified"].startswith("2024-11-21")

    recent_items = await scraper.fetch(days=14)
    assert [it["id"] for it in recent_items] == ["BAAI/New-Bench-2026"]


# ── 2. Writing context enrichment & deterministic quality gate ────────


@pytest.mark.asyncio
async def test_fetch_dataset_readme_prefers_raw_readme_and_prompt_includes_rich_context():
    mock_http = MagicMock()
    raw_readme = "---\nlicense: apache-2.0\n---\n\n# Benchmark Card\n" + ("Detailed dataset methodology explanation. " * 20)
    mock_http.get_text = AsyncMock(return_value=raw_readme)
    mock_http.get_json = AsyncMock(return_value={"cardData": {"license": "apache-2.0"}})

    hf_scraper = HuggingFaceScraper(http_client=mock_http)
    ds_old = {
        "id": "nvidia/Old-Dataset",
        "downloads": 1420,
        "likes": 24,
        "created_at": "2026-10-01T00:00:00Z",
        "last_modified": "2026-12-10T00:00:00Z",
        "activity_type": "updated",
        "description": "",
    }
    ds_mirror = {
        "id": "allenai/empty-mirror",
        "downloads": 12,
        "likes": 0,
        "created_at": "2026-12-11T00:00:00Z",
        "last_modified": "2026-12-11T00:00:00Z",
        "activity_type": "new",
        "description": "",
        "readme": "---\nlicense: mit\n---\n",
    }

    await fetch_dataset_readmes([ds_old, ds_mirror], hf_scraper)
    _annotate_dataset_and_model_metadata(
        [ds_old, ds_mirror],
        ref_date=insights_verifier._parse_date("2026-12-12"),
    )

    assert ds_old["older_than_30d"] is True
    assert ds_old["mirror_suspect"] is False
    assert ds_mirror["older_than_30d"] is False
    assert ds_mirror["mirror_suspect"] is True

    long_abstract = "A" * 520 + " final crucial conclusion sentence."
    merged_papers = _merge_dedup_papers(
        [
            {
                "source": "arxiv",
                "id": "2612.16947v1",
                "arxiv_id": "2612.16947",
                "title": "CMed-Eval",
                "authors": ["Author A", "Author B"],
                "abstract": long_abstract,
                "published_at": "2026-12-10",
                "url": "https://arxiv.org/abs/2612.16947",
            },
            {
                "source": "hf_papers",
                "id": "2612.16947",
                "arxiv_id": "2612.16947",
                "title": "CMed-Eval",
                "organization": "Shanghai AI Lab",
                "affiliations": ["Shanghai AI Lab"],
                "upvotes": 42,
                "summary": "Short summary",
            },
        ]
    )
    assert len(merged_papers) == 1
    assert merged_papers[0]["organization"] == "Shanghai AI Lab"
    assert len(merged_papers[0]["abstract"]) > 520

    prompt = format_insights_prompt(
        all_datasets=[ds_old, ds_mirror],
        blog_activity=[],
        github_activity=[],
        papers=merged_papers,
        datasets_by_type={},
        lab_activity={"labs": {"research_labs": {"nvidia": {"datasets": [ds_old], "models": []}, "allen_ai": {"datasets": [ds_mirror], "models": []}}}},
        period={"start": "2026-12-05", "end": "2026-12-12"},
    )

    assert "Detailed dataset methodology explanation." in prompt
    assert "禁止写成累计下载" in prompt
    assert "疑似镜像/无正文说明" in prompt
    assert "final crucial conclusion sentence." in prompt
    assert "arXiv:2612.16947" in prompt
    assert "作者: Author A, Author B" in prompt
    assert "作者机构: Shanghai AI Lab" in prompt


def _sample_scan_report():
    return {
        "period": {"days": 7, "start": "2026-12-05T00:00:00", "end": "2026-12-12T00:00:00"},
        "datasets": [
            {
                "id": "internlm/Sage-Med-Preview-Eval-Data",
                "source": "huggingface",
                "downloads": 318,
                "likes": 2,
                "created_at": "2026-12-10T00:00:00Z",
                "last_modified": "2026-12-10T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "nvidia/Nemotron-Hierarchy-v1",
                "source": "huggingface",
                "downloads": 622,
                "likes": 8,
                "created_at": "2026-10-22T00:00:00Z",
                "last_modified": "2026-12-08T00:00:00Z",
                "activity_type": "updated",
                "older_than_30d": True,
            },
        ],
        "github_activity": [
            {
                "org": "google-deepmind",
                "repos_updated": [
                    {
                        "name": "science-skills",
                        "full_name": "google-deepmind/science-skills",
                        "url": "https://github.com/google-deepmind/science-skills",
                        "stars": 3794,
                    }
                ],
            }
        ],
        "papers": [
            {
                "source": "arxiv",
                "id": "2612.16947v1",
                "arxiv_id": "2612.16947",
                "title": "CMed-Eval",
                "url": "https://arxiv.org/abs/2612.16947",
            }
        ],
    }


def test_verifier_passes_clean_report_and_catches_all_target_defects(tmp_path):
    report = _sample_scan_report()
    clean_md = """### 1. 关键发现

#### 1.1 InternLM 于12月10日公开 Sage-Med 评估档案 [P0]

- **详情**：`internlm/Sage-Med-Preview-Eval-Data` 于 2026-12-10 发布，下载量为 318。论文《CMed-Eval》（`arXiv:2612.16947`）同日发表。历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，本期于 2026-12-08 更新元数据，近 30 天下载 622。同期仓库 `google-deepmind/science-skills` 达 3,794 星。
- **商业意义**：医疗评估正从知识答题转向临床应用与人类判断复核。

### 3.1 数据需求信号

| 数据类型 | 需求信号 | 需求强度 | 与上期变化 |
| --- | --- | --- | --- |
| 中文医疗评估 | Sage-Med 与 CMed-Eval 同日发布 | 🔴极强 | 新增 |
"""
    assert insights_verifier.verify_insights_text(clean_md, report) == []

    bad_md = """### 1. 关键发现

#### 1.1 历史更新写成新发布 [P0]

- **详情**：`nvidia/Nemotron-Hierarchy-v1` 于 2026-12-08 发布，累计下载 622 次。另有编造数据集 `fakeorg/hallucinated-ds` 和未出现论文 `arXiv:2612.99999`。扫描材料中的记录显示所给数据卡摘要不足以确认。
- **商业意义**：集识光年应优先验证客户需求，仍需客户访谈验证，不宜大规模招募专家。

### 3.1 数据需求信号

| 数据类型 | 需求信号 | 需求强度 | 与上期变化 |
| --- | --- | --- | --- |
| 测试 | 测试 | 🟠强 | 新增 |
"""
    violations = insights_verifier.verify_insights_text(bad_md, report)
    codes = {v.code for v in violations}
    assert "UNVERIFIED_IDENTIFIER" in codes
    assert "UNVERIFIED_ARXIV_ID" in codes
    assert "OLDER_30D_CUMULATIVE_DOWNLOAD" in codes
    assert "UPDATED_AS_NEW_RELEASE" in codes
    assert "FORBIDDEN_INTERNAL_TONE" in codes

    # Verify CLI writes feedback file and returns non-zero on failure
    insights_file = tmp_path / "insights.md"
    report_file = tmp_path / "report.json"
    feedback_file = tmp_path / "feedback.txt"
    insights_file.write_text(bad_md, encoding="utf-8")
    report_file.write_text(json.dumps(report), encoding="utf-8")

    rc = verify_insights.main(
        [
            "--insights", str(insights_file),
            "--report-json", str(report_file),
            "--feedback-out", str(feedback_file),
        ]
    )
    assert rc == 1
    assert feedback_file.exists()
    fb_text = feedback_file.read_text(encoding="utf-8")
    assert "fakeorg/hallucinated-ds" in fb_text
    assert "arXiv:2612.99999" in fb_text


def _wrap_draft(detail_line: str) -> str:
    return (
        "### 1. 关键发现\n\n"
        "#### 1.1 测试发现 [P0]\n\n"
        f"- **详情**：{detail_line}\n"
        "- **商业意义**：客观行业观察。\n\n"
        "### 3.1 数据需求信号\n\n"
        "| 数据类型 | 需求信号 | 需求强度 | 与上期变化 |\n"
        "| --- | --- | --- | --- |\n"
        "| 测试 | 信号 | 🟠强 | 新增 |\n"
    )


@pytest.mark.parametrize(
    "bad_detail",
    [
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载622次。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量 1,420。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量为 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量：1.2万。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量达 12.5k。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，有 622 次下载。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，622次下载。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，被下载 622 次。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1`（下载 622，点赞 8）原创建于 2026-10-22。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，downloads: 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，622 downloads。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，downloaded 622 times。",
        "历史条目 nvidia/Nemotron-Hierarchy-v1 原创建于 2026-10-22，下载 622。",
        "622 次下载的 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22；该数据集下载 622。",
    ],
)
def test_verifier_catches_unqualified_downloads_for_older_than_30d_hf_items(bad_detail: str) -> None:
    report = _sample_scan_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(bad_detail), report)
    codes = [v.code for v in violations]
    assert "OLDER_30D_UNQUALIFIED_DOWNLOAD" in codes, (bad_detail, violations)


@pytest.mark.parametrize(
    "ok_detail",
    [
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，近 30 天下载 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，近30天下载量为 1,420。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，最近 30 天下载 622 次。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，过去 30 天有 622 次下载。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，30 天滚动下载 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，30天内下载 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量（近 30 天）为 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 622（近 30 天）。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 622（非累计，近 30 天）。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，622 次下载（近 30 天）。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，622 downloads in the last 30 days。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，30-day downloads: 622。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22；该数据集近 30 天下载 1,420。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，暂不开放直接下载。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载大小 20 GB。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 100.5 GB。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 3 个分片。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 2026-12-08。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载 100 万条样本。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量增长 20%。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，下载量尚不能直接等同于商业付费规模。",
        "历史条目 `nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，而 `internlm/Sage-Med-Preview-Eval-Data` 下载 318。",
        "`internlm/Sage-Med-Preview-Eval-Data` 于 2026-12-10 发布，下载 318。",
    ],
)
def test_verifier_allows_30d_qualified_and_non_count_downloads(ok_detail: str) -> None:
    report = _sample_scan_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(ok_detail), report)
    assert violations == [], (ok_detail, violations)


def test_verifier_catches_unqualified_second_old_item_and_avoids_duplicate_cumulative_code() -> None:
    report = _sample_scan_report()
    report["datasets"].append(
        {
            "id": "nvidia/Old-Second",
            "source": "huggingface",
            "downloads": 200,
            "created_at": "2026-09-01T00:00:00Z",
            "last_modified": "2026-12-08T00:00:00Z",
            "activity_type": "updated",
            "older_than_30d": True,
        }
    )
    mixed = _wrap_draft(
        "`nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，近 30 天下载 622，"
        "另一条目 `nvidia/Old-Second` 原创建于 2026-09-01，下载 200。"
    )
    violations = insights_verifier.verify_insights_text(mixed, report)
    unqual = [v for v in violations if v.code == "OLDER_30D_UNQUALIFIED_DOWNLOAD"]
    assert len(unqual) == 1
    assert "nvidia/Old-Second" in unqual[0].message

    cum = _wrap_draft("`nvidia/Nemotron-Hierarchy-v1` 原创建于 2026-10-22，累计下载 622 次。")
    cum_codes = [v.code for v in insights_verifier.verify_insights_text(cum, report)]
    assert cum_codes == ["OLDER_30D_CUMULATIVE_DOWNLOAD"]


# ── 3. LLM fallback routing & PR policy & run_weekly contract ─────────


_INSIGHTS_ROUTE_ENV_VARS = (
    "INSIGHTS_OPENAI_API_KEY",
    "SENTINEL_CODEX_API_KEY",
    "INSIGHTS_OPENAI_BASE_URL",
    "OPENAI_BASE_URL",
    "LLM_BASE_URL",
    "INSIGHTS_OPENAI_MODEL",
    "OPENAI_MODEL",
    "LLM_MODEL",
    "INSIGHTS_MODEL",
    "INSIGHTS_BASE_URL",
    "SENTINEL_ANTHROPIC_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "SENTINEL_BASE_URL",
    "INSIGHTS_API_KEY",
    "SENTINEL_ANTHROPIC_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_API_KEY",
    "INSIGHTS_ANTHROPIC_MODEL",
)


def _set_all_anthropic_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-BACKUP-SECRET-456")
    monkeypatch.setenv("INSIGHTS_API_KEY", "kly-proxy-INSIGHTS-ANTHROPIC-789")
    monkeypatch.setenv("SENTINEL_ANTHROPIC_KEY", "kly-proxy-ANTHROPIC-TUNNEL-012")
    monkeypatch.setenv("LLM_API_KEY", "sk-ant-LLM-345")
    monkeypatch.setenv("INSIGHTS_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("SENTINEL_ANTHROPIC_BASE_URL", "https://sentinel.knowlyr.com")
    monkeypatch.setenv("SENTINEL_BASE_URL", "https://sentinel.knowlyr.com")
    monkeypatch.setenv("INSIGHTS_ANTHROPIC_MODEL", "claude-opus-4-20250514")


def test_analyze_insights_routes_only_through_sentinel_codex(monkeypatch):
    for var in _INSIGHTS_ROUTE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    _set_all_anthropic_env(monkeypatch)

    # Anthropic keys alone never produce a writing route.
    assert analyze_insights.detect_api_configs() == []
    assert analyze_insights.detect_api_config() is None

    monkeypatch.setenv("SENTINEL_CODEX_API_KEY", "kly-proxy-CODEX-SECRET-123")
    configs = analyze_insights.detect_api_configs()
    assert len(configs) == 1
    assert configs[0]["provider"] == "openai_compatible"
    assert configs[0]["base_url"] == analyze_insights.DEFAULT_SENTINEL_OPENAI_BASE_URL
    assert configs[0]["model"] == analyze_insights.DEFAULT_CODEX_MODEL
    assert "anthropic" not in json.dumps(configs).lower()
    assert "claude" not in json.dumps(configs).lower()

    # No Anthropic SDK path, backup model, or crew SSOT route is left in the module.
    for name in (
        "_anthropic_completion",
        "DEFAULT_ANTHROPIC_MODEL",
        "HAS_CREW",
        "resolve_model_config",
        "invoke_with_fallback",
    ):
        assert not hasattr(analyze_insights, name), name


def test_analyze_insights_codex_failure_does_not_fall_back_or_leak_secrets(monkeypatch, capsys):
    for var in _INSIGHTS_ROUTE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    _set_all_anthropic_env(monkeypatch)
    monkeypatch.setenv("SENTINEL_CODEX_API_KEY", "kly-proxy-CODEX-SECRET-123")
    monkeypatch.setenv("INSIGHTS_OPENAI_MODEL", "gpt-6.1-sol")

    configs = analyze_insights.detect_api_configs()
    assert [c["provider"] for c in configs] == ["openai_compatible"]

    calls = []

    def fake_codex(**kwargs):
        calls.append(kwargs["model"])
        req = httpx.Request("POST", "https://sentinel.knowlyr.com/v1/chat/completions")
        resp = httpx.Response(403, request=req, text="forbidden kly-proxy-CODEX-SECRET-123")
        raise httpx.HTTPStatusError("403 forbidden kly-proxy-CODEX-SECRET-123", request=req, response=resp)

    poisoned_anthropic = MagicMock()
    monkeypatch.setitem(sys.modules, "anthropic", poisoned_anthropic)
    monkeypatch.setattr(analyze_insights, "_openai_chat_completion", fake_codex)

    with pytest.raises(httpx.HTTPStatusError):
        analyze_insights.invoke_insights_model(
            configs,
            system_prompt="sys",
            user_message="msg",
            requested_model=None,
            max_tokens=1024,
            max_attempts=2,
        )

    # 403 is not retried and there is no second route to switch to.
    assert calls == ["gpt-6.1-sol"]
    assert not poisoned_anthropic.mock_calls

    # A stray non-Codex route handed in by a caller is refused, not called.
    with pytest.raises(RuntimeError, match="只走 Sentinel Codex"):
        analyze_insights.invoke_insights_model(
            [
                {
                    "provider": "anthropic",
                    "base_url": "https://api.anthropic.com",
                    "api_key": "sk-ant-BACKUP-SECRET-456",
                    "model": "claude-opus-4-20250514",
                    "source": "Anthropic API (direct)",
                }
            ],
            system_prompt="sys",
            user_message="msg",
            requested_model=None,
            max_tokens=1024,
        )
    assert not poisoned_anthropic.mock_calls

    out_err = capsys.readouterr()
    combined = out_err.out + out_err.err
    assert "kly-proxy-CODEX-SECRET-123" not in combined
    assert "sk-ant-BACKUP-SECRET-456" not in combined


def test_analyze_insights_model_override_never_sends_claude_names_to_codex(monkeypatch):
    calls = []

    def fake_codex(**kwargs):
        calls.append(kwargs["model"])
        return "### 1. 关键发现\nok"

    monkeypatch.setattr(analyze_insights, "_openai_chat_completion", fake_codex)
    route = {
        "provider": "openai_compatible",
        "base_url": "https://sentinel.knowlyr.com/v1",
        "api_key": "kly-proxy-test",
        "model": "gpt-6.1-sol",
        "source": "Codex route",
    }

    _, _, used = analyze_insights.invoke_insights_model(
        [route], system_prompt="s", user_message="m", requested_model="claude-opus-4-20250514", max_tokens=16
    )
    assert used == "gpt-6.1-sol"
    _, _, used = analyze_insights.invoke_insights_model(
        [route], system_prompt="s", user_message="m", requested_model="gpt-7-test", max_tokens=16
    )
    assert used == "gpt-7-test"
    _, _, used = analyze_insights.invoke_insights_model(
        [route], system_prompt="s", user_message="m", requested_model=None, max_tokens=16
    )
    assert used == "gpt-6.1-sol"
    assert calls == ["gpt-6.1-sol", "gpt-7-test", "gpt-6.1-sol"]


def test_weekly_insights_workflow_has_no_anthropic_key():
    workflow = (ROOT / ".github" / "workflows" / "weekly-insights.yml").read_text(encoding="utf-8")
    assert "ANTHROPIC" not in workflow.upper()
    assert "SENTINEL_CODEX_API_KEY: ${{ secrets.SENTINEL_CODEX_API_KEY }}" in workflow


def test_publish_pr_policy_prevents_next_week_loss_and_handles_broken_same_week_pr():
    open_earlier = [
        {
            "number": 178,
            "title": "前沿洞察 W39：前一周未合并",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/178",
            "body": "- publish Frontier Insights W39 through 2026-11-28 in zh/en",
            "createdAt": "2026-11-28T02:15:00Z",
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "BLOCKED",
            "statusCheckRollup": [{"name": "CI", "conclusion": "SUCCESS"}],
        }
    ]
    # Next Saturday (2026-12-05) while W39 is still open and main max is W38: must advance to W40!
    week_res = publish_pr_policy.resolve_auto_week(38, open_earlier, "2026-12-05")
    assert week_res["week"] == "W40"
    assert len(week_res["earlier_open_prs"]) == 1

    # Same-week PR (#207) is conflicting & CI failed: keep W41 and open a fresh PR on a new branch
    broken_same_week = [
        {
            "number": 207,
            "title": "前沿洞察 W41：旧自动草稿",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/207",
            "body": "- publish Frontier Insights W41 through 2026-12-12 in zh/en",
            "createdAt": "2026-12-12T02:20:00Z",
            "mergeable": "CONFLICTING",
            "mergeStateStatus": "DIRTY",
            "statusCheckRollup": [{"name": "CI", "conclusion": "FAILURE"}],
        }
    ]
    same_week_res = publish_pr_policy.resolve_auto_week(40, broken_same_week, "2026-12-12")
    assert same_week_res["week"] == "W41"
    decision = publish_pr_policy.decide_pr_action("W41", "2026-12-12", broken_same_week)
    assert decision["action"] == "create"
    assert decision["reason"] == "existing_pr_unhealthy"

    # Healthy same-date PR skips redundant duplicate
    healthy_same_week = [
        {
            "number": 230,
            "title": "前沿洞察 W42：健康草稿",
            "url": "https://github.com/liuxiaotong/knowlyr-website/pull/230",
            "body": "- publish Frontier Insights W42 through 2026-12-19 in zh/en",
            "createdAt": "2026-12-19T02:20:00Z",
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "CLEAN",
            "statusCheckRollup": [{"name": "CI", "conclusion": "SUCCESS"}],
        }
    ]
    healthy_decision = publish_pr_policy.decide_pr_action("W42", "2026-12-19", healthy_same_week)
    assert healthy_decision["action"] == "skip_healthy_same_date"


def test_run_weekly_sh_commits_all_required_assets_and_never_mutates_existing_prs():
    script = (ROOT / "run_weekly.sh").read_text(encoding="utf-8")
    for expected in (
        'assets/imgs/og/${year}-${week}-en.png',
        'assets/imgs/qr/${year}-${week}-en.png',
        '"llms.txt"',
        '".well-known/llms.txt"',
        '"llms-full.txt"',
        '"llms-manifest.json"',
        "scripts/build.py --no-fetch llms",
        "verify_insights.py",
        "--feedback-file",
        "publish_pr_policy.py",
    ):
        assert expected in script, f"Missing expected entry in run_weekly.sh: {expected}"

    # Must never force-push, close, or edit existing PRs
    assert "--force" not in script.replace("worktree remove --force", "")
    assert "gh pr close" not in script
    assert "gh pr edit" not in script


def test_recent_issues_duplicate_warnings_are_non_blocking(tmp_path):
    website_dir = tmp_path / "website"
    (website_dir / "insights" / ".contexts").mkdir(parents=True)
    issues = [
        {"week": "W41", "year": "2026", "date_start": "2026-12-05", "date_end": "2026-12-12", "title": "W41"},
        {"week": "W40", "year": "2026", "date_start": "2026-11-28", "date_end": "2026-12-05", "title": "W40"},
        {"week": "W39", "year": "2026", "date_start": "2026-11-21", "date_end": "2026-11-28", "title": "W39"},
        {"week": "W38", "year": "2026", "date_start": "2026-11-14", "date_end": "2026-11-21", "title": "W38"},
    ]
    (website_dir / "insights" / ".issues.json").write_text(json.dumps(issues), encoding="utf-8")
    (website_dir / "insights" / ".contexts" / "2026-W41.json").write_text(
        json.dumps({"findings": [{"priority": "P0", "title": "T", "detail": "`allenai/dr-tulu2-web` 与 arXiv:2612.01234"}]}),
        encoding="utf-8",
    )
    (website_dir / "insights" / ".contexts" / "2026-W38.json").write_text(
        json.dumps({"findings": [{"priority": "P0", "title": "Old", "detail": "`nvidia/too-old`"}]}),
        encoding="utf-8",
    )

    recent = insights_verifier.load_recent_issues(website_dir, limit=3, before_date="2026-12-19")
    assert [r["week"] for r in recent] == ["W41", "W40", "W39"]
    prompt_md = insights_verifier.format_recent_issues_prompt(recent)
    assert "allenai/dr-tulu2-web" in prompt_md
    assert "arXiv:2612.01234" in prompt_md
    assert "延续自" in prompt_md

    report = {
        "period": {"start": "2026-12-12", "end": "2026-12-19", "days": 7},
        "datasets": [
            {"id": "allenai/dr-tulu2-web", "created_at": "2026-12-14", "downloads": 100},
            {"id": "nvidia/fresh-ds", "created_at": "2026-12-15", "downloads": 50},
            {"id": "nvidia/too-old", "created_at": "2026-12-15", "downloads": 10},
        ],
        "papers": [],
    }
    draft = (
        "### 1. 关键发现\n\n"
        "#### 1.1 示例 [P0]\n\n"
        "- **详情**：`allenai/dr-tulu2-web` 发布新版本，`nvidia/fresh-ds` 与 `nvidia/too-old` 同步出现。\n"
        "- **商业意义**：体现人类判断价值。\n\n"
        "### 3.1 数据需求信号\n\n"
        "| 数据类型 | 需求信号 | 需求强度 | 与上期变化 |\n"
        "| --- | --- | --- | --- |\n"
        "| 检索 | 示例 | 🟠强 | ↑ |\n"
    )
    warnings = insights_verifier.find_duplicate_identifier_warnings(draft, recent, report=report)
    assert len(warnings) == 1
    assert warnings[0].code == "DUPLICATE_RECENT_IDENTIFIER"
    assert warnings[0].excerpt == "allenai/dr-tulu2-web"
    assert "W41" in warnings[0].message

    insights_file = tmp_path / "insights.md"
    report_file = tmp_path / "report.json"
    warnings_out = tmp_path / "warnings.txt"
    insights_file.write_text(draft, encoding="utf-8")
    report_file.write_text(json.dumps(report), encoding="utf-8")
    rc = verify_insights.main(
        [
            "--insights",
            str(insights_file),
            "--report-json",
            str(report_file),
            "--website-dir",
            str(website_dir),
            "--warnings-out",
            str(warnings_out),
        ]
    )
    assert rc == 0
    assert "allenai/dr-tulu2-web" in warnings_out.read_text(encoding="utf-8")

    pipeline_md = (ROOT / "pipeline-CLAUDE.md").read_text(encoding="utf-8")
    assert "重复条目只有在有新版本或新数据时才进重点" in pipeline_md
    assert "延续自哪一期" in pipeline_md
    assert "优先写完整标识" in pipeline_md


def _verifier_regression_report() -> dict:
    return {
        "period": {"start": "2026-12-12", "end": "2026-12-19", "days": 7},
        "datasets": [
            {
                "id": "nvidia/PhysicalAI-Event-Videos",
                "source": "huggingface",
                "downloads": 500,
                "created_at": "2026-08-28T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "updated",
                "older_than_30d": True,
            },
            {
                "id": "nvidia/PhysicalAI-Event-Videos-eval",
                "source": "huggingface",
                "downloads": 312,
                "created_at": "2026-12-16T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "nvidia/PhysicalAI-Event-Videos_v2",
                "source": "huggingface",
                "downloads": 120,
                "created_at": "2026-12-16T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "nvidia/PhysicalAI-Event-Videos.eval",
                "source": "huggingface",
                "downloads": 120,
                "created_at": "2026-12-16T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "nvidia/PhysicalAI-Event-Videos2",
                "source": "huggingface",
                "downloads": 120,
                "created_at": "2026-12-16T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "x-nvidia/PhysicalAI-Event-Videos",
                "source": "huggingface",
                "downloads": 120,
                "created_at": "2026-12-16T00:00:00Z",
                "last_modified": "2026-12-16T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "tencent/AS1Bench",
                "source": "huggingface",
                "downloads": 180,
                "created_at": "2026-12-15T00:00:00Z",
                "last_modified": "2026-12-15T00:00:00Z",
                "activity_type": "new",
                "older_than_30d": False,
            },
            {
                "id": "tencent/workbuddy-bench",
                "source": "huggingface",
                "downloads": 410,
                "created_at": "2026-07-10T00:00:00Z",
                "last_modified": "2026-12-18T00:00:00Z",
                "activity_type": "updated",
                "older_than_30d": True,
            },
            {
                "id": "acme/anniversary-ds",
                "source": "huggingface",
                "downloads": 95,
                "created_at": "2025-12-15T00:00:00Z",
                "last_modified": "2026-12-17T00:00:00Z",
                "activity_type": "updated",
                "older_than_30d": True,
            },
            {"id": "acme/Bench_train", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Bench_eval", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Model.v1", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Model.v2", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Suite/part1", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Suite/part2", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Pack v1", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/Pack v2", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/AlphaA", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
            {"id": "acme/AlphaB", "source": "huggingface", "created_at": "2026-12-15T00:00:00Z"},
        ],
        "labs_activity": {
            "labs": {
                "chinese_labs": {
                    "internlm": {
                        "datasets": [],
                        "models": [
                            {"id": "internlm/Sage-Decision-1.5-0.8B", "created_at": "2026-12-15T00:00:00Z"},
                            {"id": "internlm/Sage-Decision-1.5-2B", "created_at": "2026-12-15T00:00:00Z"},
                            {"id": "internlm/Sage-Decision-1.5-4B", "created_at": "2026-12-15T00:00:00Z"},
                            {"id": "internlm/Sage-Decision-1.5-9B", "created_at": "2026-12-15T00:00:00Z"},
                            {"id": "internlm/Sage-Decision-1.5-27B", "created_at": "2026-12-15T00:00:00Z"},
                            {"id": "internlm/Solo-Model-7B", "created_at": "2026-12-15T00:00:00Z"},
                        ],
                    }
                }
            }
        },
        "papers": [],
    }


def test_verifier_contains_identifier_enforces_full_boundaries():
    ident = "nvidia/PhysicalAI-Event-Videos"
    for positive in (
        "nvidia/PhysicalAI-Event-Videos",
        "`nvidia/PhysicalAI-Event-Videos`",
        "[nvidia/PhysicalAI-Event-Videos](https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos)",
        "[视频集](https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos)",
        "配套的nvidia/PhysicalAI-Event-Videos，本期更新",
        "（nvidia/PhysicalAI-Event-Videos）于 12 月 16 日发布",
        "Updated nvidia/PhysicalAI-Event-Videos.",
        "Updated nvidia/PhysicalAI-Event-Videos. Next sentence.",
        "NVIDIA/physicalai-event-videos",
    ):
        assert insights_verifier._contains_identifier(positive, ident), positive

    for negative in (
        "`nvidia/PhysicalAI-Event-Videos-eval`",
        "`nvidia/PhysicalAI-Event-Videos_v2`",
        "`nvidia/PhysicalAI-Event-Videos.eval`",
        "`nvidia/PhysicalAI-Event-Videos.2`",
        "`nvidia/PhysicalAI-Event-Videos2`",
        "`nvidia/PhysicalAI-Event-VideosX`",
        "`x-nvidia/PhysicalAI-Event-Videos`",
        "`x_nvidia/PhysicalAI-Event-Videos`",
        "`x.nvidia/PhysicalAI-Event-Videos`",
        "`anvidia/PhysicalAI-Event-Videos`",
        "`1nvidia/PhysicalAI-Event-Videos`",
        "[评测集](https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos-eval)",
    ):
        assert not insights_verifier._contains_identifier(negative, ident), negative


@pytest.mark.parametrize(
    "ok_detail",
    [
        (
            "`nvidia/PhysicalAI-Event-Videos-eval` 于 2026 年 12 月 16 日发布，"
            "包含 329 段五秒视频，下载量为 312；配套的 `nvidia/PhysicalAI-Event-Videos` "
            "创建于 2026 年 8 月 28 日，本期于 12 月 16 日更新。"
        ),
        "`nvidia/PhysicalAI-Event-Videos-eval` 于 2026-12-16 首次发布，累计下载 312 次。",
        "`nvidia/PhysicalAI-Event-Videos_v2` 于 12 月 16 日发布。",
        "`nvidia/PhysicalAI-Event-Videos.eval` 于 12 月 16 日发布。",
        "`nvidia/PhysicalAI-Event-Videos2` 于 12 月 16 日发布。",
        "`x-nvidia/PhysicalAI-Event-Videos` 于 12 月 16 日发布。",
        (
            "[PhysicalAI-Event-Videos-eval]"
            "(https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos-eval) "
            "于 12 月 16 日发布，累计下载 312 次。"
        ),
    ],
)
def test_verifier_boundary_matching_does_not_false_positive_on_prefix_siblings(ok_detail: str):
    report = _verifier_regression_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(ok_detail), report)
    assert violations == [], (ok_detail, violations)


@pytest.mark.parametrize(
    ("bad_detail", "expected_code"),
    [
        ("`nvidia/PhysicalAI-Event-Videos` 于 2026 年 12 月 16 日发布。", "UPDATED_AS_NEW_RELEASE"),
        ("nvidia/PhysicalAI-Event-Videos 于 2026-12-16 发布。", "UPDATED_AS_NEW_RELEASE"),
        (
            "[`nvidia/PhysicalAI-Event-Videos`]"
            "(https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos) 于 12 月 16 日发布。",
            "UPDATED_AS_NEW_RELEASE",
        ),
        (
            "[PhysicalAI-Event-Videos]"
            "(https://huggingface.co/datasets/nvidia/PhysicalAI-Event-Videos) 于 12 月 16 日发布。",
            "UPDATED_AS_NEW_RELEASE",
        ),
        ("（nvidia/PhysicalAI-Event-Videos）于 12 月 16 日发布。", "UPDATED_AS_NEW_RELEASE"),
        ("于 12 月 16 日发布 nvidia/PhysicalAI-Event-Videos.", "UPDATED_AS_NEW_RELEASE"),
        ("`nvidia/PhysicalAI-Event-Videos` 本周新发布。", "UPDATED_AS_NEW_RELEASE"),
        ("`nvidia/PhysicalAI-Event-Videos` 原创建于 2026-08-28，累计下载 500 次。", "OLDER_30D_CUMULATIVE_DOWNLOAD"),
    ],
)
def test_verifier_boundary_matching_still_catches_real_old_item_violations(
    bad_detail: str,
    expected_code: str,
):
    report = _verifier_regression_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(bad_detail), report)
    codes = [v.code for v in violations]
    assert expected_code in codes, (bad_detail, violations)


@pytest.mark.parametrize(
    "ok_detail",
    [
        (
            "`tencent/AS1Bench` 于 12 月 15 日发布，`tencent/workbuddy-bench` 本期更新，"
            "覆盖代码、Web、办公、安全和幻灯片任务。"
        ),
        "`tencent/AS1Bench` 于 2026-12-15 发布, `tencent/workbuddy-bench` 本期更新。",
        "`tencent/AS1Bench` 于 12 月 15 日发布；`tencent/workbuddy-bench` 本期更新。",
        "`tencent/AS1Bench` 于 12 月 15 日发布; `tencent/workbuddy-bench` 本期更新。",
        "`tencent/AS1Bench` 于 12 月 15 日发布、`tencent/workbuddy-bench` 本期更新。",
        "`tencent/workbuddy-bench` 本期更新，`tencent/AS1Bench` 于 12 月 15 日发布。",
        "`tencent/AS1Bench` 本周新发布，`tencent/workbuddy-bench` 本期更新。",
        "`tencent/AS1Bench` 于 12 月 15 日发布并更新 `tencent/workbuddy-bench`。",
        "`tencent/AS1Bench` 包含 4,498 条查询并于 12 月 15 日发布，`tencent/workbuddy-bench` 本期更新。",
        "`acme/anniversary-ds` 于 2025 年 12 月 15 日发布，本期于 12 月 17 日更新。",
    ],
)
def test_verifier_release_date_attribution_prevents_cross_item_false_positives(ok_detail: str):
    report = _verifier_regression_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(ok_detail), report)
    assert violations == [], (ok_detail, violations)


@pytest.mark.parametrize(
    "bad_detail",
    [
        "`tencent/workbuddy-bench` 于 12 月 15 日发布。",
        "`tencent/workbuddy-bench` 于 2026-12-15 发布。",
        "`tencent/AS1Bench` 本期更新，`tencent/workbuddy-bench` 于 12 月 15 日发布。",
        "`tencent/AS1Bench` 于 12 月 15 日发布，`tencent/workbuddy-bench` 也于 12 月 15 日发布。",
        "`tencent/AS1Bench` 本期更新，`tencent/workbuddy-bench` 本周新发布。",
        "`tencent/workbuddy-bench` 覆盖代码和办公任务，于 12 月 15 日发布。",
        "`tencent/AS1Bench` 和 `tencent/workbuddy-bench` 均于 12 月 15 日发布。",
        "`tencent/AS1Bench`、`tencent/workbuddy-bench` 于 12 月 15 日发布。",
        "12 月 15 日发布的 `tencent/workbuddy-bench` 覆盖代码任务。",
    ],
)
def test_verifier_release_date_attribution_still_catches_real_false_releases(bad_detail: str):
    report = _verifier_regression_report()
    violations = insights_verifier.verify_insights_text(_wrap_draft(bad_detail), report)
    assert any(
        v.code == "UPDATED_AS_NEW_RELEASE" and "tencent/workbuddy-bench" in v.message
        for v in violations
    ), (bad_detail, violations)


@pytest.mark.parametrize(
    "series_ident",
    [
        "internlm/Sage-Decision-1.5",
        "InternLM/sage-decision-1.5",
        "acme/Bench",
        "acme/Model",
        "acme/Suite",
        "acme/Pack",
    ],
)
def test_verifier_allows_multi_variant_series_prefix_with_non_blocking_warning(series_ident: str):
    report = _verifier_regression_report()
    draft = _wrap_draft(f"本周推出 `{series_ident}` 系列条目。")
    assert insights_verifier.verify_insights_text(draft, report) == []
    warnings = insights_verifier.find_series_abbreviation_warnings(draft, report)
    assert len(warnings) == 1
    assert warnings[0].code == "SERIES_ABBREVIATION_IDENTIFIER"
    assert warnings[0].excerpt == series_ident


@pytest.mark.parametrize(
    "invalid_ident",
    [
        "fakeorg/hallucinated-ds",
        "internlm/Sage-Decision-2.0",
        "internlm/Solo-Model",
        "internlm/Sage-Dec",
        "internlm/Sage-Decision-1.5-",
        "acme/Alpha",
    ],
)
def test_verifier_still_blocks_fabricated_single_variant_or_unseparated_identifiers(invalid_ident: str):
    report = _verifier_regression_report()
    draft = _wrap_draft(f"本周提及 `{invalid_ident}`。")
    violations = insights_verifier.verify_insights_text(draft, report)
    assert any(
        v.code == "UNVERIFIED_IDENTIFIER" and v.excerpt == invalid_ident
        for v in violations
    ), (invalid_ident, violations)


def test_verify_insights_cli_logs_series_warning_without_blocking_or_polluting_dup_warnings(
    tmp_path, capsys
):
    report = _verifier_regression_report()
    draft = _wrap_draft("InternLM 创建 `internlm/Sage-Decision-1.5` 系列模型。")
    insights_file = tmp_path / "insights.md"
    report_file = tmp_path / "report.json"
    warnings_out = tmp_path / "dup_warnings.txt"
    insights_file.write_text(draft, encoding="utf-8")
    report_file.write_text(json.dumps(report), encoding="utf-8")

    rc = verify_insights.main(
        [
            "--insights",
            str(insights_file),
            "--report-json",
            str(report_file),
            "--warnings-out",
            str(warnings_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "SERIES_ABBREVIATION_IDENTIFIER" in captured.out
    assert "internlm/Sage-Decision-1.5" in captured.out
    assert not warnings_out.exists()
