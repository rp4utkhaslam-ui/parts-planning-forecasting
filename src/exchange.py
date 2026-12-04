"""Annona Exchange: a mock B2B parts marketplace between dealers in the same network.

Everything here is simulated for demos. Peer members, their listings and their purchase requests are
generated from a fixed seed per company, so the same company always shows the same network. Trades you
make are saved to data/exchange/<company>.json and written to the mock ERP through the connector.

Sell side: your excess (on hand above the order-up-to level) and dead stock (no sales in 52 weeks)
          become suggested listings at a discount to cost.
Buy side:  parts below their reorder point are matched to peer listings of the same part number,
          so you can buy faster (and usually cheaper) than a new supplier order.
"""
from __future__ import annotations

import json
import zlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.config import ROOT

DIR = ROOT / "data" / "exchange"
FEE = 0.03                      # seller fee on each completed trade
MEMBER_CITIES = [("Des Moines, IA", 140), ("Omaha, NE", 210), ("Sioux Falls, SD", 260), ("Kansas City, MO", 190),
                 ("Fargo, ND", 380), ("Madison, WI", 290), ("Lincoln, NE", 160), ("Rochester, MN", 230),
                 ("Peoria, IL", 310), ("Cedar Rapids, IA", 120)]


def _rng(v: str, salt: str = "") -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{v}|{salt}".encode()))


# ---------------------------------------------------------------- network (simulated peers)
def members(v: str, n: int = 8) -> pd.DataFrame:
    r = _rng(v, "members")
    pick = r.choice(len(MEMBER_CITIES), n, replace=False)
    rows = []
    for k, i in enumerate(sorted(pick)):
        city, miles = MEMBER_CITIES[i]
        rows.append({"member_id": f"M{k + 1:02d}", "member": f"Member {k + 1:02d}", "city": city,
                     "miles": miles, "ship_days": int(1 + miles // 150),
                     "rating": round(float(r.uniform(4.2, 4.9)), 1), "trades": int(r.integers(12, 240))})
    return pd.DataFrame(rows)


def network_listings(v: str, series: pd.DataFrame, short_items: set[str]) -> pd.DataFrame:
    """Peer listings. Parts you are short on are more likely to be listed, so the demo always has matches."""
    r = _rng(v, "listings")
    mem = members(v)
    items = series.groupby("item_id", as_index=False).agg(
        description=("description", "first"), category=("category", "first"),
        unit_cost=("unit_cost", "first"), mean_week=("mean_week", "sum"))
    p = np.where(items["item_id"].isin(short_items), 0.6, 0.12)
    items = items[r.random(len(items)) < p].copy()
    n = len(items)
    m = mem.sample(n=n, replace=True, random_state=int(r.integers(1e9))).reset_index(drop=True)
    items = items.reset_index(drop=True)
    items["member_id"], items["member"], items["city"] = m["member_id"], m["member"], m["city"]
    items["ship_days"], items["rating"] = m["ship_days"], m["rating"]
    items["qty"] = np.maximum(1, np.ceil(items["mean_week"].clip(lower=0.2) * r.uniform(3, 12, n))).astype(int)
    items["discount"] = r.uniform(0.12, 0.40, n).round(2)
    items["ask"] = (items["unit_cost"] * (1 - items["discount"])).round(2)
    items["listing_id"] = [f"L{v[:2].upper()}{1000 + i}" for i in range(n)]
    return items[["listing_id", "member_id", "member", "city", "ship_days", "rating", "item_id",
                  "description", "category", "qty", "unit_cost", "ask", "discount"]]


# ---------------------------------------------------------------- your position
def position(series: pd.DataFrame, on_hand: np.ndarray, on_order: np.ndarray, rop: np.ndarray, out: np.ndarray) -> pd.DataFrame:
    t = series[["uid", "item_id", "location_id", "location_name", "description", "category", "abc",
                "unit_cost", "lead_time_weeks", "weeks_with_demand_52"]].copy()
    t["on_hand"], t["on_order"], t["rop"], t["out"] = on_hand, on_order, rop, out
    t["ip"] = t["on_hand"] + t["on_order"]
    dead = t["weeks_with_demand_52"] == 0
    t["excess"] = np.where(dead, t["on_hand"], np.maximum(t["on_hand"] - t["out"], 0)).round(0)
    t["reason"] = np.where(dead, "Dead stock (no sales in 52 weeks)", "Above order-up-to level")
    t["short"] = np.where((t["ip"] < t["rop"]) & (t["out"] > t["ip"]), np.ceil(t["out"] - t["ip"]), 0)
    return t


def sell_suggestions(pos: pd.DataFrame, discount: float, listed: set[str]) -> pd.DataFrame:
    x = pos[(pos["excess"] >= 1) & ~pos["uid"].isin(listed)].copy()
    x["qty"] = x["excess"].astype(int)
    x["ask"] = (x["unit_cost"] * (1 - discount)).round(2)
    x["book_value"] = x["qty"] * x["unit_cost"]
    x["net_recovery"] = x["qty"] * x["ask"] * (1 - FEE)
    return x.sort_values("book_value", ascending=False)


def buy_matches(pos: pd.DataFrame, net: pd.DataFrame) -> pd.DataFrame:
    need = pos[pos["short"] > 0][["uid", "item_id", "location_id", "location_name", "short", "lead_time_weeks", "unit_cost", "abc"]]
    m = need.merge(net.drop(columns=["unit_cost"]), on="item_id")
    if m.empty:
        return m
    m["buy_qty"] = np.minimum(m["short"], m["qty"]).astype(int)
    m = m[m["buy_qty"] > 0].copy()
    m["cost"] = m["buy_qty"] * m["ask"]
    m["savings"] = m["buy_qty"] * (m["unit_cost"] - m["ask"])
    m["days_saved"] = (m["lead_time_weeks"] * 7 - m["ship_days"]).round(0)
    # Best offer per need: cheapest, then fastest. Then share each listing across your locations, A parts first.
    m = m.sort_values(["uid", "ask", "ship_days"]).drop_duplicates("uid")
    m = m.sort_values(["abc", "savings"], ascending=[True, False])
    taken = m.groupby("listing_id")["buy_qty"].cumsum() - m["buy_qty"]
    m["buy_qty"] = np.minimum(m["buy_qty"], (m["qty"] - taken).clip(lower=0)).astype(int)
    m = m[m["buy_qty"] > 0].copy()
    m["cost"] = m["buy_qty"] * m["ask"]
    m["savings"] = m["buy_qty"] * (m["unit_cost"] - m["ask"])
    return m


# ---------------------------------------------------------------- saved state
def _path(v: str):
    return DIR / f"{v}.json"


def load_state(v: str) -> dict:
    p = _path(v)
    if p.exists():
        return json.loads(p.read_text())
    return {"my_listings": [], "requests": [], "bought": {}, "ledger": []}


def save_state(v: str, st: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    _path(v).write_text(json.dumps(st, indent=1, default=str))


def reset(v: str) -> None:
    _path(v).unlink(missing_ok=True)


def publish_listings(v: str, st: dict, rows: pd.DataFrame) -> int:
    """Add your listings, then simulate which peers ask to buy them (about 40% get a request)."""
    r = _rng(v, f"requests{len(st['my_listings'])}")
    mem = members(v)
    n0 = len(st["my_listings"])
    for k, x in enumerate(rows.itertuples(index=False)):
        lid = f"Y{n0 + k + 1:04d}"
        st["my_listings"].append({"listing_id": lid, "uid": x.uid, "item_id": x.item_id, "location_id": x.location_id,
                                  "description": x.description, "qty": int(x.qty), "ask": float(x.ask),
                                  "unit_cost": float(x.unit_cost), "listed": datetime.now().isoformat(timespec="minutes")})
        if r.random() < 0.4:
            p = mem.iloc[int(r.integers(len(mem)))]
            st["requests"].append({"request_id": f"R{len(st['requests']) + 1:04d}", "listing_id": lid,
                                   "member": p["member"], "city": p["city"], "item_id": x.item_id,
                                   "location_id": x.location_id, "description": x.description,
                                   "qty": int(max(1, round(x.qty * r.uniform(0.3, 1.0)))),
                                   "offer": round(float(x.ask) * float(r.choice([1.0, 1.0, 0.95, 0.9])), 2)})
    return len(rows)


def record(st: dict, side: str, member: str, item_id: str, location_id: str, qty: float, price: float) -> dict:
    gross = qty * price
    fee = gross * FEE if side == "Sold" else 0.0
    e = {"ts": datetime.now().isoformat(timespec="minutes"), "side": side, "member": member, "item_id": item_id,
         "location_id": location_id, "qty": qty, "price": price, "gross": round(gross, 2), "fee": round(fee, 2),
         "net": round(gross - fee, 2)}
    st["ledger"].append(e)
    return e


def expected_date(ship_days: int) -> str:
    return (datetime.now().date() + timedelta(days=int(ship_days))).isoformat()
