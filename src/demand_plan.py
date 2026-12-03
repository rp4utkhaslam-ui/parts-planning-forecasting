"""Demand plan: planner overrides, review flags, roll-ups and published plan versions.

Sits on top of the forecasts the pipeline already produces (arrays["F"], 26 weeks per
SKU-location). Nothing here re-runs the forecast: overrides adjust the statistical
forecast, and the adjusted forecast feeds the recommended stock levels.

Storage (outside git): data/plans/<company>/overrides.json and data/plans/<company>/published/*.npz
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA

PLANS = DATA / "plans"
NEAR = 13                      # weeks of forecast that drive today's stock levels
REASONS = ["Promotion or sales event", "Known large order", "New part or new location", "Phase-out or supersession",
           "Supplier or supply issue", "Market or season shift", "Correcting a data problem", "Other"]
KINDS = {"pct": "Change by %", "add": "Add units per week", "set": "Set units per week"}


# ---------------------------------------------------------------- storage
def _dir(v: str) -> Path:
    d = PLANS / v
    (d / "published").mkdir(parents=True, exist_ok=True)
    return d


def load_overrides(v: str) -> list[dict]:
    p = _dir(v) / "overrides.json"
    return json.loads(p.read_text()) if p.exists() else []


def save_overrides(v: str, ovs: list[dict]) -> None:
    (_dir(v) / "overrides.json").write_text(json.dumps(ovs, indent=1))


def add_override(v: str, uids: list[str], scope: str, start: str, end: str, kind: str, value: float,
                 reason: str, note: str, user: str = "planner") -> dict:
    ov = {"id": uuid.uuid4().hex[:8], "uids": list(uids), "scope": scope, "start": start, "end": end,
          "kind": kind, "value": float(value), "reason": reason, "note": note, "user": user,
          "created": time.strftime("%Y-%m-%d %H:%M")}
    ovs = load_overrides(v)
    ovs.append(ov)
    save_overrides(v, ovs)
    return ov


def delete_overrides(v: str, ids: set[str]) -> None:
    save_overrides(v, [o for o in load_overrides(v) if o["id"] not in ids])


def key(v: str) -> str:
    """A string that changes whenever the overrides change (used as a cache key)."""
    return json.dumps(load_overrides(v), sort_keys=True)


# ---------------------------------------------------------------- applying overrides
def forecast_dates(meta: dict, weeks: int) -> pd.DatetimeIndex:
    return pd.date_range(start=meta["forecast_start"], periods=weeks, freq="W-MON")


def apply(series: pd.DataFrame, F: np.ndarray, fdates: pd.DatetimeIndex, ovs: list[dict]) -> np.ndarray:
    """Final forecast = statistical forecast with every override applied, oldest first."""
    out = np.asarray(F, float).copy()
    pos = pd.Series(np.arange(len(series)), index=series["uid"].to_numpy())
    for o in ovs:
        rows = pos.reindex(o["uids"]).dropna().astype(int).to_numpy()
        cols = np.where((fdates >= pd.Timestamp(o["start"])) & (fdates <= pd.Timestamp(o["end"])))[0]
        if not len(rows) or not len(cols):
            continue
        blk = out[np.ix_(rows, cols)]
        if o["kind"] == "pct":
            blk = blk * (1 + o["value"] / 100)
        elif o["kind"] == "add":
            blk = blk + o["value"]
        else:
            blk = np.full_like(blk, o["value"])
        out[np.ix_(rows, cols)] = np.maximum(blk, 0)
    return out


def adjusted_series(series: pd.DataFrame, F: np.ndarray, final: np.ndarray) -> pd.DataFrame:
    """Shift each part's weekly demand rate by its override over the next 13 weeks, so stock levels follow."""
    delta = (final[:, :NEAR] - F[:, :NEAR]).mean(1)
    if not np.any(np.abs(delta) > 1e-9):
        return series
    s = series.copy()
    s["mean_week"] = np.maximum(s["mean_week"].to_numpy() + delta, 0)
    raised = (delta > 0) & (s["weeks_with_demand_52"].to_numpy() == 0)
    s.loc[raised, "weeks_with_demand_52"] = 2          # a planner-added part should be stocked
    return s


def touched(series: pd.DataFrame, ovs: list[dict]) -> np.ndarray:
    ids = {u for o in ovs for u in o["uids"]}
    return series["uid"].isin(ids).to_numpy()


# ---------------------------------------------------------------- review flags
def flags(series: pd.DataFrame, D: np.ndarray, F: np.ndarray, final: np.ndarray, mase: pd.DataFrame,
          winners: pd.DataFrame, fdates: pd.DatetimeIndex) -> pd.DataFrame:
    """Parts a planner should look at, with the reason and the dollars at stake."""
    cost = series["unit_cost"].to_numpy()
    nxt = final[:, :NEAR].sum(1)
    last = D[:, -NEAR:].sum(1)
    ly = D[:, -52:-52 + NEAR].sum(1) if D.shape[1] >= 52 else last
    reasons = [[] for _ in range(len(series))]

    big = (np.abs(nxt - last) * cost > 500) & ((last == 0) | (np.abs(nxt / np.maximum(last, 1e-9) - 1) > 0.5))
    for i in np.where(big)[0]:
        reasons[i].append("Big change")

    win = winners.set_index("group")["winner"].to_dict()
    m = mase.set_index("unique_id")
    err = np.array([m.at[u, win.get(g)] if u in m.index and win.get(g) in m.columns else np.nan
                    for u, g in zip(series["uid"], series["group"])])
    hi = (err > 1.5) & (nxt * cost > 250)
    for i in np.where(hi)[0]:
        reasons[i].append("High forecast error")

    lt = series["lead_time_weeks"].to_numpy().astype(int)
    cs = np.cumsum(final, 1)
    lt_need = cs[np.arange(len(series)), np.clip(lt, 1, final.shape[1]) - 1]
    avail = series["on_hand"].to_numpy() + series["on_order"].to_numpy()
    short = (lt_need > avail) & (lt_need - avail > 0.5) & (series["abc"].isin(["A", "B"]).to_numpy())
    for i in np.where(short)[0]:
        reasons[i].append("Stock-out risk")

    first = np.argmax(D > 0, 1)
    new = (D.sum(1) > 0) & (first >= D.shape[1] - 26)
    for i in np.where(new)[0]:
        reasons[i].append("New part")

    wk = int(fdates[0].isocalendar().week)
    gap = (series["season_peak_week"].to_numpy() - wk) % 52
    peak = series["seasonal"].to_numpy() & (gap <= 8) & (nxt * cost > 250)
    for i in np.where(peak)[0]:
        reasons[i].append("Season peak soon")

    out = series[["uid", "item_id", "location_id", "description", "category", "abc", "supplier_name"]].copy()
    out["flags"] = ["; ".join(r) for r in reasons]
    out["n_flags"] = [len(r) for r in reasons]
    out["last_13w_units"] = last
    out["same_13w_last_year"] = ly
    out["next_13w_units"] = nxt
    out["next_13w_value"] = nxt * cost
    out["dollar_swing"] = np.abs(nxt - last) * cost
    out = out[out["n_flags"] > 0]
    return out.sort_values(["n_flags", "dollar_swing"], ascending=False)


# ---------------------------------------------------------------- roll-ups
GROUPS = {"Total": None, "Category": "category", "Location": "location_name", "Supplier": "supplier_name",
          "ABC class": "abc", "Demand pattern": "group"}


def rollup(series: pd.DataFrame, M: np.ndarray, dates: pd.DatetimeIndex, by: str | None, measure: str,
           monthly: bool) -> pd.DataFrame:
    """Matrix (parts x weeks) -> long table of group x period values."""
    w = {"Units": np.ones(len(series)), "Sales value ($)": series["price"].to_numpy(),
         "Cost value ($)": series["unit_cost"].to_numpy()}[measure]
    df = pd.DataFrame(M * w[:, None], columns=dates)
    df["grp"] = "Total" if by is None else series[by].astype(str).to_numpy()
    g = df.groupby("grp").sum().T
    g.index = pd.DatetimeIndex(g.index)
    if monthly:
        g = g.groupby(g.index.to_period("M")).sum()
        g.index = g.index.to_timestamp()
    return g


# ---------------------------------------------------------------- published plans
def publish(v: str, series: pd.DataFrame, final: np.ndarray, fdates: pd.DatetimeIndex, label: str,
            n_overrides: int) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    np.savez_compressed(_dir(v) / "published" / f"{stamp}.npz", final=final.astype(np.float32),
                        uids=series["uid"].to_numpy().astype(str), dates=np.asarray(fdates.strftime("%Y-%m-%d"), dtype=str),
                        meta=json.dumps({"label": label, "published": time.strftime("%Y-%m-%d %H:%M"),
                                         "overrides": n_overrides}))
    return stamp


def versions(v: str) -> list[dict]:
    out = []
    for p in sorted((_dir(v) / "published").glob("*.npz"), reverse=True):
        z = np.load(p, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        out.append({"file": p.name, **m})
    return out


def load_version(v: str, file: str, series: pd.DataFrame, fdates: pd.DatetimeIndex) -> np.ndarray:
    """A published plan re-aligned to today's parts and weeks (missing cells are NaN)."""
    z = np.load(_dir(v) / "published" / file, allow_pickle=False)
    old = pd.DataFrame(z["final"], index=z["uids"], columns=pd.DatetimeIndex(z["dates"]))
    return old.reindex(index=series["uid"].to_numpy(), columns=fdates).to_numpy(float)


def export_wide(series: pd.DataFrame, F: np.ndarray, final: np.ndarray, fdates: pd.DatetimeIndex) -> str:
    cols = ["item_id", "location_id", "description", "category", "supplier_name", "abc", "group"]
    df = series[cols].rename(columns={"group": "demand_pattern"}).copy()
    df["statistical_26w"] = F.sum(1).round(2)
    df["final_26w"] = final.sum(1).round(2)
    wk = pd.DataFrame(final.round(2), columns=[d.strftime("%Y-%m-%d") for d in fdates])
    return pd.concat([df.reset_index(drop=True), wk], axis=1).to_csv(index=False)
