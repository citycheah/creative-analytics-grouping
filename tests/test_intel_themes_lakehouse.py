"""Tests for federated `intel_themes` incremental dissection & dynamic multi-brand clustering."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from intel_core.gemini import FinOpsGuard, GeminiMediaClient
from intel_core.storage import HumanOverrideStore, read_parquet_table, write_parquet_table

from intel_themes import (
    run_dynamic_competitive_pipeline,
    run_lakehouse_dissection,
    select_unseen_assets,
)

EU_LAKEHOUSE = Path(__file__).resolve().parents[2] / "data" / "eu_auto_lakehouse"


def _copy_sample_lakehouse(tmp_path: Path) -> Path:
    dest = tmp_path / "eu_auto_lakehouse"
    shutil.copytree(EU_LAKEHOUSE, dest)
    return dest


def test_incremental_duckdb_antijoin_and_vision_dissection(tmp_path: Path):
    if not EU_LAKEHOUSE.exists():
        pytest.skip("eu_auto_lakehouse fixture not generated")

    lh = _copy_sample_lakehouse(tmp_path)
    # Start without silver/dim_creative_dissection -> all 50 assets are unseen
    shutil.rmtree(lh / "silver" / "dim_creative_dissection", ignore_errors=True)
    unseen_initial = select_unseen_assets(lh / "silver")
    assert len(unseen_initial) == 50

    calls: list[dict] = []

    def fake_transport(prompt: str, contents: list, config_meta: dict):
        calls.append(config_meta)
        return {
            "text": json.dumps(
                {
                    "belongs_to_brand": True,
                    "matched_brand_id": config_meta.get("evaluated_brand_id", "BMW"),
                    "confidence": 0.91,
                    "category": "automotive",
                    "core_concept_summary": "800V fast-charge electric SUV range hero",
                    "messaging_angle": "EV Range & Fast Charging",
                    "visual_style_tags": ["studio", "ev"],
                    "hook_type": "product_demo",
                    "hook_transcript": "Up to 620 km WLTP range",
                    "time_to_brand_sec": 1.1,
                    "has_voiceover": True,
                    "has_captions": True,
                    "cta_text": "Configure Now",
                    "cta_clarity_score": 5,
                }
            ),
            "prompt_token_count": 300,
            "candidates_token_count": 80,
        }

    # Pre-seed 47 existing rows via offline fallback, leaving 3 unseen assets for live Vision client
    assets_df = read_parquet_table(lh / "silver" / "dim_creative_asset")
    seed_df = read_parquet_table(lh / "bronze" / "seed_creative_dissection")
    partial_keys = set(assets_df["media_hash_key"].head(47).astype(str))
    partial_diss = seed_df[seed_df["media_hash_key"].astype(str).isin(partial_keys)].copy()
    partial_diss["prompt_version"] = "creative_dissection_v2"
    write_parquet_table(
        partial_diss,
        lh / "silver" / "dim_creative_dissection",
        table_name="dim_creative_dissection",
    )

    unseen_delta = select_unseen_assets(lh / "silver")
    assert len(unseen_delta) == 3

    ledger = tmp_path / "finops.csv"
    client = GeminiMediaClient(
        model="gemini-2.5-flash",
        prompt_version="creative_dissection_v2",
        transport=fake_transport,
        finops_guard=FinOpsGuard(max_budget_usd=2.0, ledger_path=ledger),
    )
    summary = run_lakehouse_dissection(lh, gemini_client=client)
    assert summary["unseen_assets"] == 3
    assert summary["newly_dissected"] == 3
    assert len(calls) == 3
    assert all(c["thinking_budget"] == 0 for c in calls)

    # Running a second time is idempotent -> 0 unseen assets, 0 Gemini calls
    unseen_after = select_unseen_assets(lh / "silver")
    assert len(unseen_after) == 0


def test_dynamic_multibrand_clustering_and_prior_centroid_stability(tmp_path: Path):
    if not EU_LAKEHOUSE.exists():
        pytest.skip("eu_auto_lakehouse fixture not generated")

    lh = _copy_sample_lakehouse(tmp_path)
    # Materialize silver/dim_creative_dissection using offline seed/heuristic mode
    run_lakehouse_dissection(lh, gemini_client=None)

    # Weekly Run 1: discovers themes dynamically (zero hardcoded taxonomy)
    res1 = run_dynamic_competitive_pipeline(
        lh,
        run_id="run_w1",
        visual_weight=0.30,
        umap_components=30,
        merge_threshold=0.94,
        prior_sim_threshold=0.85,
        persist=True,
    )
    assert res1["assets_clustered"] >= 45
    assert res1["themes_discovered"] >= 4
    assert res1["battleground_count"] >= 1
    assert set(res1["brand_hhi"].keys()) >= {"BMW", "Mercedes-Benz", "Audi", "Porsche"}
    assert Path(res1["dim_themes_path"]).exists()
    assert Path(res1["centroids_path"]).exists()

    first_tids = set(res1["dim_themes_df"]["theme_id"].unique())
    assert len(first_tids) == res1["themes_discovered"]

    # Check fatigue calculation generated valid age/decay stats
    fatigue = res1["fatigue_df"]
    assert not fatigue.empty
    assert (fatigue["avg_creative_age_weeks"] >= 1).all()

    # Weekly Run 2 with same data + saved prior centroids -> exact centroid-matched theme_id reuse!
    res2 = run_dynamic_competitive_pipeline(
        lh,
        run_id="run_w2",
        visual_weight=0.30,
        umap_components=30,
        merge_threshold=0.94,
        prior_sim_threshold=0.85,
        prior_centroids_path=res1["centroids_path"],
        persist=False,
    )
    second_tids = set(res2["dim_themes_df"]["theme_id"].unique())
    assert first_tids == second_tids

    # Apply HITL override promoting rejected asset -> included in next clustering run
    assets_df = read_parquet_table(lh / "silver" / "dim_creative_asset")
    diss_df = read_parquet_table(lh / "silver" / "dim_creative_dissection")
    rejected_rows = diss_df[diss_df["belongs_to_brand"] == False]  # noqa: E712
    if not rejected_rows.empty:
        mkey = str(rejected_rows.iloc[0]["media_hash_key"])
        matched_asset = assets_df[assets_df["media_hash_key"] == mkey]
        if not matched_asset.empty:
            aid = str(matched_asset.iloc[0]["asset_id"])
            store = HumanOverrideStore(lh / "overrides")
            store.write_override(
                target_key_type="asset_id",
                target_key_value=aid,
                field_name="belongs_to_brand",
                human_value="true",
                reviewer="qa@intel.eu",
                ai_value="false",
                reason="Verified OEM teaser",
            )
            res3 = run_dynamic_competitive_pipeline(lh, run_id="run_w3", persist=False)
            assert res3["assets_clustered"] >= res1["assets_clustered"] + 1


def test_relative_media_resolution_and_asset_context_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    import pandas as pd
    from intel_core.media import compute_format_fit_score
    from intel_core.schemas import DimCreativeAsset
    from PIL import Image

    lh = tmp_path / "lh"
    media_dir = lh / "media"
    bronze_dir = lh / "bronze"
    silver_dir = lh / "silver"
    media_dir.mkdir(parents=True, exist_ok=True)
    bronze_dir.mkdir(parents=True, exist_ok=True)
    silver_dir.mkdir(parents=True, exist_ok=True)

    # Create two local JPEGs under lakehouse/media/ while CWD is outside lakehouse
    other_cwd = tmp_path / "outside_cwd"
    other_cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(other_cwd)

    assets = []
    ctx_payload = {}
    for idx, (brand, ch, ar) in enumerate(
        [("BMW", "youtube_paid", "16:9"), ("Porsche", "youtube_paid", "16:9")], start=1
    ):
        aid = f"asset_yt_{idx}"
        img_path = media_dir / f"{aid}.jpg"
        Image.new("RGB", (320, 180), color=(20 * idx, 80, 160)).save(img_path, format="JPEG")
        assets.append(
            DimCreativeAsset(
                asset_id=aid,
                phash=None,
                brand_id_raw=brand,
                source_connector="youtube_organic",
                media_type="video",
                media_uri=f"media/{aid}.jpg",
                aspect_ratio=ar,
                duration_sec=25.0,
                first_seen_date=dt.date(2026, 10, 5),
                last_seen_date=dt.date(2026, 10, 12),
            ).model_dump(mode="python")
        )
        ctx_payload[aid] = {
            "ad_copy": f"{brand} 800V fast charging demo",
            "channel_group": ch,
            "platform_url": f"https://www.youtube.com/watch?v=vid_{idx}",
            "page_name": brand,
        }

    write_parquet_table(pd.DataFrame(assets), silver_dir / "dim_creative_asset", table_name="dim_creative_asset")
    (bronze_dir / "asset_context.json").write_text(json.dumps(ctx_payload), encoding="utf-8")

    # Minimal silver_ad_delivery_raw so clustering can resolve spend
    write_parquet_table(
        pd.DataFrame(
            [
                {
                    "occurrence_id": "occ_1",
                    "week_start": dt.date(2026, 10, 5),
                    "country_iso": "DE",
                    "asset_id": "asset_yt_1",
                    "media_hash_key": "asset_yt_1",
                    "channel_group": "youtube_paid",
                    "publisher_name": "YouTube",
                    "campaign_id": "cmp_1",
                    "candidate_brand_ids": ["BMW"],
                    "raw_impressions": 10000,
                    "raw_reach_est": 8000,
                    "raw_eu_total_reach": None,
                    "snapshot_ts": dt.datetime(2026, 10, 5, tzinfo=dt.UTC),
                    "is_weekly_interpolated": False,
                    "raw_spend_local": 85.0,
                    "currency": "EUR",
                    "raw_spend_usd": 92.65,
                    "is_spend_modeled": True,
                }
            ]
        ),
        silver_dir / "silver_ad_delivery_raw",
        table_name="silver_ad_delivery_raw",
    )

    seen_contents: list[list] = []

    def fake_transport(model: str, contents: list, config_meta: dict):
        seen_contents.append(contents)
        return {
            "text": json.dumps(
                {
                    "belongs_to_brand": True,
                    "matched_brand_id": config_meta.get("evaluated_brand_id", "BMW"),
                    "confidence": 0.93,
                    "category": "automotive",
                    "core_concept_summary": "800V fast charging demo",
                    "messaging_angle": "EV Range",
                    "visual_style_tags": ["ev", "video"],
                    "hook_type": "product_demo",
                    "hook_transcript": "800V charging",
                    "time_to_brand_sec": 1.0,
                    "has_voiceover": True,
                    "has_captions": True,
                    "cta_text": "Learn More",
                    "cta_clarity_score": 4,
                }
            ),
            "input_tokens": 200,
            "output_tokens": 60,
        }

    client = GeminiMediaClient(
        model="gemini-2.5-flash",
        prompt_version="creative_dissection_v2",
        transport=fake_transport,
        finops_guard=FinOpsGuard(max_budget_usd=2.0, ledger_path=tmp_path / "costs.csv"),
    )
    res = run_lakehouse_dissection(lh, gemini_client=client)
    assert res["newly_dissected"] == 2
    assert len(seen_contents) == 2
    # First element in contents is the resolved absolute lakehouse/media/*.jpg path
    assert Path(str(seen_contents[0][0])).is_file()
    assert "800V fast charging demo" in str(seen_contents[0][-1])
    assert "youtube_paid" in str(seen_contents[0][-1])

    diss_df = read_parquet_table(silver_dir / "dim_creative_dissection")
    expected_fit = compute_format_fit_score(
        aspect_ratio="16:9", duration_sec=25.0, channel_group="youtube_paid", media_type="video"
    )
    assert float(diss_df.iloc[0]["format_fit_score"]) == pytest.approx(expected_fit)

    # Verify competitive pipeline also resolves relative media/ paths directly against lakehouse_dir
    comp_res = run_dynamic_competitive_pipeline(lh, run_id="run_rel", min_cluster_size=2, persist=False)
    assert comp_res["assets_clustered"] == 2


def test_dissection_checkpoint_batch_persists_partial_progress(tmp_path: Path) -> None:
    if not EU_LAKEHOUSE.exists():
        pytest.skip("eu_auto_lakehouse fixture not generated")

    lh = _copy_sample_lakehouse(tmp_path)
    shutil.rmtree(lh / "silver" / "dim_creative_dissection", ignore_errors=True)
    assets_df = read_parquet_table(lh / "silver" / "dim_creative_asset").head(3).copy()
    write_parquet_table(assets_df, lh / "silver" / "dim_creative_asset", table_name="dim_creative_asset")

    calls = {"n": 0}

    def flaky_transport(model: str, contents: list, config_meta: dict):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise RuntimeError("Simulated mid-batch error")
        return {
            "text": json.dumps(
                {
                    "belongs_to_brand": True,
                    "matched_brand_id": config_meta.get("evaluated_brand_id", "BMW"),
                    "confidence": 0.9,
                    "category": "automotive",
                    "core_concept_summary": f"Concept {calls['n']}",
                    "messaging_angle": "EV Range",
                    "visual_style_tags": ["ev"],
                    "hook_type": "product_demo",
                    "hook_transcript": "Test",
                    "time_to_brand_sec": 1.0,
                    "has_voiceover": False,
                    "has_captions": True,
                    "cta_text": "Learn More",
                    "cta_clarity_score": 4,
                }
            ),
            "input_tokens": 200,
            "output_tokens": 60,
        }

    client = GeminiMediaClient(
        model="gemini-2.5-flash",
        prompt_version="creative_dissection_v2",
        transport=flaky_transport,
        finops_guard=FinOpsGuard(max_budget_usd=2.0, ledger_path=tmp_path / "costs.csv"),
    )
    with pytest.raises(RuntimeError, match="Simulated mid-batch error"):
        run_lakehouse_dissection(lh, gemini_client=client, checkpoint_batch_size=1)

    # First 2 checkpointed batches must remain persisted on disk!
    persisted = read_parquet_table(lh / "silver" / "dim_creative_dissection")
    assert len(persisted) == 2
    assert len(select_unseen_assets(lh / "silver")) == 1


def test_dissection_retries_transient_503_and_flushes_in_finally(tmp_path: Path) -> None:
    if not EU_LAKEHOUSE.exists():
        pytest.skip("eu_auto_lakehouse fixture not generated")

    lh = _copy_sample_lakehouse(tmp_path)
    shutil.rmtree(lh / "silver" / "dim_creative_dissection", ignore_errors=True)
    assets_df = read_parquet_table(lh / "silver" / "dim_creative_asset").head(2).copy()
    write_parquet_table(assets_df, lh / "silver" / "dim_creative_asset", table_name="dim_creative_asset")

    calls = {"n": 0}

    def recovering_transport(model: str, contents: list, config_meta: dict):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("503 UNAVAILABLE: Temporary demand spike")
        return {
            "text": json.dumps(
                {
                    "belongs_to_brand": True,
                    "matched_brand_id": config_meta.get("evaluated_brand_id", "BMW"),
                    "confidence": 0.91,
                    "category": "automotive",
                    "core_concept_summary": f"Recovered Concept {calls['n']}",
                    "messaging_angle": "EV Range",
                    "visual_style_tags": ["ev"],
                    "hook_type": "product_demo",
                    "hook_transcript": "Test",
                    "time_to_brand_sec": 1.0,
                    "has_voiceover": False,
                    "has_captions": True,
                    "cta_text": "Learn More",
                    "cta_clarity_score": 4,
                }
            ),
            "input_tokens": 200,
            "output_tokens": 60,
        }

    client = GeminiMediaClient(
        model="gemini-2.5-flash",
        prompt_version="creative_dissection_v2",
        transport=recovering_transport,
        finops_guard=FinOpsGuard(max_budget_usd=2.0, ledger_path=tmp_path / "costs.csv"),
    )
    res = run_lakehouse_dissection(
        lh,
        gemini_client=client,
        checkpoint_batch_size=10,
        transient_backoff_secs=(0.0, 0.0),
    )
    assert res["newly_dissected"] == 2
    assert len(select_unseen_assets(lh / "silver")) == 0


def test_dissection_does_not_retry_permanent_400_generate_content(tmp_path: Path) -> None:
    import datetime as dt

    import pandas as pd
    from intel_core.schemas import DimCreativeAsset
    from PIL import Image

    lh = tmp_path / "lh"
    (lh / "media").mkdir(parents=True, exist_ok=True)
    (lh / "bronze").mkdir(parents=True, exist_ok=True)
    (lh / "silver").mkdir(parents=True, exist_ok=True)

    aid = "asset_400"
    Image.new("RGB", (320, 180), color=(40, 80, 120)).save(lh / "media" / f"{aid}.jpg", format="JPEG")
    asset_df = pd.DataFrame(
        [
            DimCreativeAsset(
                asset_id=aid,
                phash=None,
                brand_id_raw="BMW",
                source_connector="meta_ad_lib_eu",
                media_type="image",
                media_uri=f"media/{aid}.jpg",
                aspect_ratio="4:5",
                duration_sec=None,
                first_seen_date=dt.date(2026, 10, 5),
                last_seen_date=dt.date(2026, 10, 12),
            ).model_dump(mode="python")
        ]
    )
    write_parquet_table(asset_df, lh / "silver" / "dim_creative_asset", table_name="dim_creative_asset")
    (lh / "bronze" / "asset_context.json").write_text(json.dumps({}), encoding="utf-8")

    calls = {"n": 0}

    def permanent_400_transport(model: str, contents: list, config_meta: dict):
        calls["n"] += 1
        raise RuntimeError("400 INVALID_ARGUMENT: generateContent failed on malformed image")

    client = GeminiMediaClient(
        model="gemini-2.5-flash",
        prompt_version="creative_dissection_v2",
        transport=permanent_400_transport,
        finops_guard=FinOpsGuard(max_budget_usd=2.0, ledger_path=tmp_path / "costs.csv"),
        max_retries=0,
    )
    with pytest.raises(RuntimeError, match="400 INVALID_ARGUMENT"):
        run_lakehouse_dissection(
            lh,
            gemini_client=client,
            checkpoint_batch_size=10,
            transient_backoff_secs=(0.0, 0.0),
        )
    assert calls["n"] == 1
