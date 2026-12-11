import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.exceptions import NotFittedError

from account_sharing import AccountSharingDetector, build_features
from account_sharing.features import prepare_events


def event(user="alice", minute=0, ip="203.0.113.10", **changes):
    row = {
        "User ID": user,
        "Login Timestamp": (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=minute)).isoformat(),
        "Login Successful": True, "IP Address": ip, "ASN": 123,
        "Country": "BR", "Region": "CE", "City": "Fortaleza",
        "Device Type": "desktop", "OS Name and Version": "Linux 1",
        "Browser Name and Version": "Firefox 1", "Round-Trip Time [ms]": 20,
    }
    return row | changes


@pytest.fixture
def logs():
    rows = []
    # Many stable accounts form DBSCAN core points, plus diverse sharing profiles.
    for user in range(45):
        for step in range(4):
            rows.append(event(str(user), step * 120, f"198.51.{user}.10"))
    for user in range(45, 60):
        for step in range(8):
            rows.append(event(
                str(user), step * (user - 43), f"192.0.{step % 2}.10",
                **{"ASN": 100 + step % 2, "Device Type": "mobile" if step % 2 else "desktop",
                   "Country": "US" if step % 2 else "BR", "Round-Trip Time [ms]": 10 + step * user},
            ))
    return pd.DataFrame(rows)


def test_known_features_and_success_filter():
    logs = pd.DataFrame([
        event(minute=20, ip="203.0.114.1", **{"Device Type": "mobile", "ASN": 456}),
        event(minute=0), event("bob", minute=10),
        event("mallory", minute=5, **{"Login Successful": "False"}),
        event("mallory", minute=6, **{"Login Successful": 0}),
    ])
    accounts, contexts = build_features(logs)
    alice = accounts.loc["alice"]
    assert accounts.index.tolist() == ["alice"]
    assert alice["total_logins"] == 2
    assert alice["n_unique_full_contexts"] == alice["n_unique_devices"] == 2
    assert alice["context_entropy"] == 1
    assert alice["primary_context_share"] == 0.5
    assert alice["rapid_context_switches"] == alice["rapid_geo_switches"] == 1
    assert alice["rapid_switch_rate"] == 1
    assert len(contexts) == 1
    context = contexts.iloc[0]
    assert context["n_unique_users"] == 2
    assert context["user_entropy"] == 1
    assert context["rapid_account_switches"] == 1


def test_cleaning_missing_rtt_ipv6_and_duplicate_indices():
    logs = pd.DataFrame([
        event(ip="2001:db8::1", **{"ASN": 123.0, "City": " - "}),
        event(minute=1, ip="2001:db8::2", **{"City": None}),
        event("bad", **{"Login Timestamp": "not-a-date"}),
        event("", minute=4),
    ]).drop(columns="Round-Trip Time [ms]")
    logs.index = [0, 0, 0, 0]
    clean = prepare_events(logs)
    assert len(clean) == 2
    assert clean["subnet"].nunique() == 1
    assert clean["full_context_id"].nunique() == 1
    accounts, _ = build_features(logs)
    assert accounts.iloc[0]["rtt_std"] == 0


def test_schema_and_insufficient_history():
    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(pd.DataFrame())
    with pytest.raises(ValueError, match="at least 2 accounts"):
        AccountSharingDetector().fit(pd.DataFrame([event(), event(minute=1)]))
    with pytest.raises(ValueError, match="at least 2 contexts"):
        AccountSharingDetector().fit(pd.DataFrame([
            event(), event(minute=1), event("bob", minute=2), event("bob", minute=3),
        ]))
    with pytest.raises(NotFittedError):
        AccountSharingDetector().predict(pd.DataFrame([event()]))


def test_label_independence_and_input_not_mutated(logs):
    before = logs.copy(deep=True)
    baseline = build_features(logs)
    labeled = logs.assign(**{"Is Attack IP": True, "Is Account Takeover": True})
    for expected, actual in zip(baseline, build_features(labeled)):
        assert_frame_equal(expected, actual)
    assert_frame_equal(logs, before)


def test_model_output_serialization_and_batch_independence(logs, tmp_path):
    model = AccountSharingDetector().fit(logs)
    result = model.predict(logs)
    for table, score in [(result.accounts, "sharing_risk_score"), (result.contexts, "multi_account_risk_score")]:
        assert table[score].between(0, 100).all()
        assert np.isfinite(table[score]).all()
    assert set(result.accounts["risk_tier"]) <= {"low", "medium", "high"}
    stable = result.accounts.loc[[str(user) for user in range(45)]]
    assert stable["risk_tier"].eq("low").all()
    assert stable["dbscan_outlier"].eq(0).all()
    assert result.accounts.loc[[str(user) for user in range(45, 60)], "dbscan_outlier"].eq(1).any()
    assert not result.contexts.loc[result.contexts["n_unique_users"].eq(1), "multi_account_suspect"].any()
    assert result.contexts["multi_account_suspect"].any()
    one_account = logs.loc[logs["User ID"].eq("59")]
    assert_frame_equal(model.predict(one_account).accounts, result.accounts.loc[["59"]])
    # Isolating a complete context also preserves its score.
    prepared = prepare_events(logs)
    key = result.contexts["n_unique_users"].idxmax()
    context_logs = logs.loc[prepared["full_context_id"].eq(key)]
    assert_frame_equal(model.predict(context_logs).contexts, result.contexts.loc[[key]])
    model.save(tmp_path / "model.joblib")
    loaded = AccountSharingDetector.load(tmp_path / "model.joblib")
    assert_frame_equal(loaded.predict(logs).accounts, result.accounts)
    assert_frame_equal(loaded.predict(logs).contexts, result.contexts)
    # Retraining with optional security labels cannot change either model.
    repeated = AccountSharingDetector().fit_predict(logs.assign(**{"Is Attack IP": True, "Is Account Takeover": True}))
    assert_frame_equal(repeated.accounts, result.accounts)
    assert_frame_equal(repeated.contexts, result.contexts)


def test_constant_small_training_and_empty_prediction():
    logs = pd.DataFrame([event(), event(minute=1), event("bob", ip="198.51.100.1"), event("bob", minute=1, ip="198.51.100.1")])
    model = AccountSharingDetector().fit(logs)
    result = model.predict(logs)
    assert model.metrics_["account_sharing"]["n_clusters"] == 1
    assert result.accounts["risk_tier"].eq("low").all()
    assert np.isfinite(result.accounts["pca_1"]).all()
    empty = model.predict(logs.iloc[:0])
    assert empty.accounts.empty and empty.contexts.empty
    empty = model.predict(logs.assign(**{"Login Successful": False}))
    assert empty.accounts.empty and empty.contexts.empty
    singleton = model.predict(pd.DataFrame([event()]))
    assert singleton.accounts.empty and singleton.contexts.empty


def test_cli_train_and_predict(logs, tmp_path):
    source = tmp_path / "logs.csv"
    logs.to_csv(source, index=False)
    model = tmp_path / "model.joblib"
    for command in ["train", "predict"]:
        completed = subprocess.run([
            sys.executable, "-m", "account_sharing", command, "--input", str(source),
            "--model", str(model), "--output-dir", str(tmp_path / command),
        ], capture_output=True, text=True, check=True)
        report = json.loads(completed.stdout)
        assert report["scored_accounts"] == 60
        assert (tmp_path / command / "contexts.csv").exists()
        assert json.loads((tmp_path / command / "report.json").read_text()) == report
    assert_frame_equal(pd.read_csv(tmp_path / "train/accounts.csv"), pd.read_csv(tmp_path / "predict/accounts.csv"))
