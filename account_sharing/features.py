"""Deterministic feature engineering shared by training and inference."""

from ipaddress import ip_address, ip_network
import json

import numpy as np
import pandas as pd


CATEGORICAL_COLUMNS = (
    "IP Address", "Country", "Region", "City", "Device Type",
    "OS Name and Version", "Browser Name and Version",
)
REQUIRED_COLUMNS = (
    "User ID", "Login Timestamp", "Login Successful", "ASN", *CATEGORICAL_COLUMNS,
)


def _subnet(value: str) -> str:
    try:
        address = ip_address(value)
        prefix = 24 if address.version == 4 else 64
        return str(ip_network(f"{address}/{prefix}", strict=False))
    except ValueError:
        return "unknown"


def _signature(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    # JSON prevents ambiguous concatenations when a field contains a delimiter.
    return frame[columns].apply(
        lambda row: json.dumps(row.tolist(), ensure_ascii=False, separators=(",", ":")),
        axis=1,
    )


def prepare_events(events: pd.DataFrame) -> pd.DataFrame:
    """Validate logs, retain successful events, and construct context signatures.

    Invalid dates and absent user IDs are discarded. Attack/takeover labels are
    deliberately ignored; they are neither required nor used as model features.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(events.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    events = events.reset_index(drop=True)
    frame = events.loc[:, list(REQUIRED_COLUMNS)].copy()
    frame["Login Timestamp"] = pd.to_datetime(
        frame["Login Timestamp"], errors="coerce", utc=True, format="mixed",
    )
    # Do not cast strings with astype(bool): the string 'False' is truthy.
    success = frame["Login Successful"].astype("string").str.strip().str.lower()
    frame = frame.loc[success.isin(["true", "1", "1.0"])].copy()
    frame["User ID"] = frame["User ID"].astype("string").str.strip()
    frame = frame.dropna(subset=["Login Timestamp", "User ID"])
    frame = frame.loc[frame["User ID"].ne("")].copy()
    for column in CATEGORICAL_COLUMNS:
        frame[column] = (
            frame[column].astype("string").str.strip()
            .replace({"": "unknown", "-": "unknown"}).fillna("unknown")
        )
    # 123 and 123.0 represent the same ASN across CSV and DataFrame inputs.
    asn = pd.to_numeric(frame["ASN"], errors="coerce")
    frame["ASN"] = asn.map(
        lambda value: str(int(value)) if pd.notna(value) and np.isfinite(value) else "unknown"
    )
    rtt = events.reindex(frame.index).get("Round-Trip Time [ms]", pd.Series(index=frame.index, dtype=float))
    frame["rtt"] = pd.to_numeric(rtt, errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame["rtt"] = frame["rtt"].where(frame["rtt"].ge(0))
    frame["subnet"] = frame["IP Address"].map(_subnet)
    frame["device_fingerprint"] = _signature(
        frame, ["Device Type", "OS Name and Version", "Browser Name and Version"],
    ) if len(frame) else pd.Series(index=frame.index, dtype=str)
    frame["full_context_id"] = _signature(
        frame, ["device_fingerprint", "Country", "Region", "City", "ASN", "subnet"],
    ) if len(frame) else pd.Series(index=frame.index, dtype=str)
    frame["login_hour"] = frame["Login Timestamp"].dt.hour
    return frame.reset_index(drop=True)


def _distribution(frame: pd.DataFrame, group: str, value: str, prefix: str) -> pd.DataFrame:
    counts = frame.groupby([group, value], sort=True).size().rename("count").reset_index()
    counts["p"] = counts["count"] / counts.groupby(group)["count"].transform("sum")
    counts["entropy"] = -counts["p"] * np.log2(counts["p"])
    return counts.groupby(group).agg(**{
        f"{prefix}_entropy": ("entropy", "sum"),
        f"primary_{prefix}_share": ("p", "max"),
    })


def _transitions(frame: pd.DataFrame, group: str, minutes: int) -> tuple[pd.DataFrame, pd.Series]:
    frame = frame.sort_values([group, "Login Timestamp"], kind="stable").copy()
    gap = frame["Login Timestamp"].diff().dt.total_seconds().div(60)
    nearby = frame[group].eq(frame[group].shift()) & gap.between(0, minutes)
    return frame, nearby


def build_features(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return account and context tables for entities with >=2 successful logins.

    Every call describes the supplied observation window only. A rapid switch is
    a proxy from login timestamps, not proof of overlapping sessions or people.
    """
    frame = prepare_events(events)
    users, nearby = _transitions(frame, "User ID", 60)
    users["rapid_context_switches"] = nearby & users["full_context_id"].ne(users["full_context_id"].shift())
    users["rapid_geo_switches"] = nearby & (
        users["Country"].ne(users["Country"].shift()) | users["ASN"].ne(users["ASN"].shift())
    )
    unique_columns = {
        "ips": "IP Address", "subnets_24": "subnet", "asns": "ASN",
        "countries": "Country", "cities": "City", "devices": "device_fingerprint",
        "device_types": "Device Type", "os": "OS Name and Version",
        "browsers": "Browser Name and Version", "full_contexts": "full_context_id",
    }
    accounts = users.groupby("User ID").agg(
        total_logins=("Login Timestamp", "size"),
        rapid_context_switches=("rapid_context_switches", "sum"),
        rapid_geo_switches=("rapid_geo_switches", "sum"),
        rtt_std=("rtt", "std"), hour_std=("login_hour", "std"),
        **{f"n_unique_{name}": (column, "nunique") for name, column in unique_columns.items()},
    ).join(_distribution(users, "User ID", "full_context_id", "context"))
    accounts = accounts.loc[accounts["total_logins"].ge(2)].copy()
    accounts["rapid_switch_rate"] = accounts["rapid_context_switches"] / (accounts["total_logins"] - 1)
    accounts[["rtt_std", "hour_std"]] = accounts[["rtt_std", "hour_std"]].fillna(0)

    contexts, nearby = _transitions(frame, "full_context_id", 30)
    contexts["rapid_account_switches"] = nearby & contexts["User ID"].ne(contexts["User ID"].shift())
    contexts = contexts.groupby("full_context_id").agg(
        total_logins=("Login Timestamp", "size"),
        n_unique_users=("User ID", "nunique"),
        rapid_account_switches=("rapid_account_switches", "sum"),
        rtt_std=("rtt", "std"), device_type=("Device Type", "first"),
        country=("Country", "first"), asn=("ASN", "first"),
    ).join(_distribution(frame, "full_context_id", "User ID", "user"))
    contexts = contexts.loc[contexts["total_logins"].ge(2)].copy()
    contexts["rapid_acct_switch_rate"] = contexts["rapid_account_switches"] / (contexts["total_logins"] - 1)
    contexts["users_per_login"] = contexts["n_unique_users"] / contexts["total_logins"]
    contexts["rtt_std"] = contexts["rtt_std"].fillna(0)
    return accounts, contexts
