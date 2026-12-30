"""Reproducible synthetic e-commerce dataset generator.

Generates three related CSV-ready DataFrames using synthetic data only:
- users: user_id, age_group, location, registration_date
- items: item_id, title, category, brand, price, desc_text, tags
- events: user_id, item_id, event, ts
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.config.constants import (
    DEFAULT_RANDOM_SEED,
    EVENT_CART,
    EVENT_PURCHASE,
    EVENT_VIEW,
)
from recommender.utils.paths import ensure_directory

AGE_GROUPS: tuple[str, ...] = ("18-24", "25-34", "35-44", "45-54", "55+")
LOCATIONS: tuple[str, ...] = (
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Kolkata",
    "Ahmedabad",
)

# Category catalog templates: brands, product nouns, adjectives, tags, and price ranges (USD)
CATEGORY_CATALOG: dict[str, dict[str, object]] = {
    "Electronics": {
        "brands": ("Voltix", "Auralis", "NovaTech", "PixelCore", "Kinetix"),
        "nouns": (
            "Wireless Headphones",
            "Bluetooth Speaker",
            "Mechanical Keyboard",
            "USB-C Hub",
            "Smartwatch",
            "Webcam",
            "Power Bank",
            "Gaming Mouse",
        ),
        "adjectives": ("Pro", "Compact", "Ultra", "Studio", "Lite", "Max"),
        "tags": ("audio", "wireless", "usb-c", "portable", "smart", "tech", "rechargeable"),
        "price_range": (25.0, 350.0),
    },
    "Fashion": {
        "brands": ("Veloce", "LoomCraft", "NordWear", "UrbanThread", "Solara"),
        "nouns": (
            "Running Sneakers",
            "Denim Jacket",
            "Cotton Hoodie",
            "Canvas Backpack",
            "Polo Shirt",
            "Leather Belt",
            "Travel Tote",
            "Chino Trousers",
        ),
        "adjectives": ("Classic", "Essential", "Slim", "Everyday", "Relaxed", "Heritage"),
        "tags": ("casual", "breathable", "cotton", "streetwear", "lightweight", "apparel"),
        "price_range": (18.0, 180.0),
    },
    "Home and Kitchen": {
        "brands": ("HearthLine", "PureBrew", "ChefNest", "CasaForm", "BreezeHome"),
        "nouns": (
            "French Press",
            "Ceramic Mug Set",
            "Air Fryer",
            "Desk Lamp",
            "Knife Block",
            "Vacuum Flask",
            "Storage Jar Set",
            "Electric Kettle",
        ),
        "adjectives": ("Modern", "Stainless", "Artisan", "Eco", "Compact", "Deluxe"),
        "tags": ("kitchen", "home", "durable", "stainless", "ceramic", "minimalist"),
        "price_range": (15.0, 220.0),
    },
    "Books": {
        "brands": ("Beacon Press", "Northstar Books", "InkWell Publishing", "PageTurner"),
        "nouns": (
            "Python Algorithms Guide",
            "System Design Handbook",
            "Data Science Foundations",
            "Modern Mystery Novel",
            "World History Atlas",
            "Productivity Playbook",
            "Sci-Fi Anthology",
            "Cooking Basics",
        ),
        "adjectives": ("Illustrated", "Complete", "Practical", "Revised", "Essential", "Pocket"),
        "tags": ("paperback", "hardcover", "bestseller", "learning", "fiction", "nonfiction"),
        "price_range": (9.0, 65.0),
    },
    "Sports": {
        "brands": ("ApexFit", "TrailPeak", "AeroFlex", "StridePro", "CorePulse"),
        "nouns": (
            "Yoga Mat",
            "Adjustable Dumbbells",
            "Resistance Bands",
            "Hydration Bottle",
            "Jump Rope",
            "Trekking Poles",
            "Cycling Gloves",
            "Foam Roller",
        ),
        "adjectives": ("Pro", "Endurance", "Grip", "Performance", "Flex", "All-Weather"),
        "tags": ("fitness", "outdoor", "training", "workout", "cardio", "strength"),
        "price_range": (12.0, 240.0),
    },
}


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Configuration parameters for synthetic e-commerce dataset generation."""

    num_users: int = 500
    num_items: int = 200
    num_events: int = 8000
    random_seed: int = DEFAULT_RANDOM_SEED
    start_date: str = "2025-01-01"
    history_days: int = 90
    cold_start_user_ratio: float = 0.05
    cold_start_item_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.num_users < 2:
            raise ValueError("num_users must be >= 2.")
        if self.num_items < 5:
            raise ValueError("num_items must be >= 5.")
        if self.num_events < 1:
            raise ValueError("num_events must be >= 1.")
        if self.history_days < 1:
            raise ValueError("history_days must be >= 1.")
        if not (0.0 <= self.cold_start_user_ratio < 0.5):
            raise ValueError("cold_start_user_ratio must be in [0.0, 0.5).")
        if not (0.0 <= self.cold_start_item_ratio < 0.5):
            raise ValueError("cold_start_item_ratio must be in [0.0, 0.5).")


@dataclass(frozen=True)
class GeneratedDatasets:
    """Container holding the three generated synthetic DataFrames."""

    users: pd.DataFrame
    items: pd.DataFrame
    events: pd.DataFrame


def generate_users(
    rng: np.random.Generator,
    num_users: int,
    start_dt: datetime,
) -> pd.DataFrame:
    """Generate synthetic users with registration dates before the event window."""
    user_ids = [f"U{idx:04d}" for idx in range(1, num_users + 1)]
    age_groups = rng.choice(AGE_GROUPS, size=num_users, p=[0.20, 0.34, 0.24, 0.14, 0.08])
    locations = rng.choice(LOCATIONS, size=num_users)

    # Register users between 180 days before start_dt and start_dt
    reg_offsets = rng.integers(1, 181, size=num_users)
    reg_dates = [
        (start_dt - timedelta(days=int(offset))).strftime("%Y-%m-%d")
        for offset in reg_offsets
    ]

    return pd.DataFrame(
        {
            "user_id": user_ids,
            "age_group": age_groups.tolist(),
            "location": locations.tolist(),
            "registration_date": reg_dates,
        }
    )


def generate_items(rng: np.random.Generator, num_items: int) -> pd.DataFrame:
    """Generate a balanced synthetic product catalog across 5 categories."""
    categories = list(CATEGORY_CATALOG.keys())
    rows: list[dict[str, object]] = []

    for idx in range(1, num_items + 1):
        category = categories[(idx - 1) % len(categories)]
        spec = CATEGORY_CATALOG[category]
        brands = spec["brands"]
        nouns = spec["nouns"]
        adjectives = spec["adjectives"]
        tag_pool = spec["tags"]
        low_price, high_price = spec["price_range"]  # type: ignore[misc]

        brand = str(rng.choice(brands))
        noun = str(rng.choice(nouns))
        adjective = str(rng.choice(adjectives))
        edition = int(rng.integers(1, 10))
        title = f"{brand} {adjective} {noun} {edition}"

        # Realistic positive price rounded to 2 decimal places
        raw_price = float(rng.uniform(low_price, high_price))
        price = round(max(1.0, raw_price), 2)

        chosen_tags = rng.choice(tag_pool, size=3, replace=False).tolist()
        cat_tag = category.lower().replace(" and ", "_").replace(" ", "_")
        tags = " ".join([cat_tag, brand.lower().replace(" ", "_"), *chosen_tags])

        desc_text = (
            f"{title} by {brand} in {category}. "
            f"Features {', '.join(chosen_tags)} design for everyday reliability."
        )

        rows.append(
            {
                "item_id": f"I{idx:04d}",
                "title": title,
                "category": category,
                "brand": brand,
                "price": price,
                "desc_text": desc_text,
                "tags": tags,
            }
        )

    return pd.DataFrame(rows)


def generate_events(
    rng: np.random.Generator,
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    config: SyntheticDataConfig,
    start_dt: datetime,
) -> pd.DataFrame:
    """Generate realistic user-item interactions (view -> cart -> purchase).

    Preserves the original `event` column without replacing it with numeric weights.
    """
    all_users = users_df["user_id"].tolist()
    all_items = items_df["item_id"].tolist()
    categories = list(CATEGORY_CATALOG.keys())

    # Reserve a small fraction of cold-start users and items with zero events
    num_cold_users = int(len(all_users) * config.cold_start_user_ratio)
    num_cold_items = int(len(all_items) * config.cold_start_item_ratio)
    active_users = all_users[: len(all_users) - num_cold_users] or all_users
    active_items_df = items_df.iloc[: len(all_items) - num_cold_items]
    if active_items_df.empty:
        active_items_df = items_df

    # Group active item IDs by category for preference-driven sampling
    items_by_category: dict[str, list[str]] = {
        cat: group["item_id"].tolist()
        for cat, group in active_items_df.groupby("category")
    }
    active_item_ids = active_items_df["item_id"].tolist()

    # Assign each active user a preferred category so co-occurrence & content signals emerge
    user_pref_category: dict[str, str] = {
        uid: str(rng.choice(categories)) for uid in active_users
    }

    # Skewed user activity weights (some users browse more than others)
    user_weights = rng.lognormal(mean=0.0, sigma=0.6, size=len(active_users))
    user_probs = user_weights / user_weights.sum()

    total_seconds = config.history_days * 24 * 3600
    events_rows: list[tuple[str, str, str, int]] = []
    seen_exact: set[tuple[str, str, str, int]] = set()

    def _add_event(uid: str, iid: str, event_type: str, ts_offset: int) -> None:
        clamped_offset = min(max(0, ts_offset), total_seconds - 1)
        key = (uid, iid, event_type, clamped_offset)
        while key in seen_exact:
            clamped_offset = (clamped_offset + 1) % total_seconds
            key = (uid, iid, event_type, clamped_offset)
        seen_exact.add(key)
        events_rows.append(key)

    while len(events_rows) < config.num_events:
        user_id = str(rng.choice(active_users, p=user_probs))
        pref_cat = user_pref_category[user_id]

        # 75% chance user browses inside their preferred category, 25% across full catalog
        if rng.random() < 0.75 and items_by_category.get(pref_cat):
            cat_items = items_by_category[pref_cat]
            item_id = str(rng.choice(cat_items))
        else:
            item_id = str(rng.choice(active_item_ids))

        base_offset = int(rng.integers(0, max(1, total_seconds - 3600)))
        _add_event(user_id, item_id, EVENT_VIEW, base_offset)

        # Realistic conversion funnel: view -> cart -> purchase
        if len(events_rows) < config.num_events and rng.random() < 0.28:
            cart_offset = base_offset + int(rng.integers(30, 900))
            _add_event(user_id, item_id, EVENT_CART, cart_offset)

            if len(events_rows) < config.num_events and rng.random() < 0.45:
                purchase_offset = cart_offset + int(rng.integers(60, 1800))
                _add_event(user_id, item_id, EVENT_PURCHASE, purchase_offset)

    # Sort chronologically by timestamp offset
    events_rows.sort(key=lambda row: row[3])

    formatted_rows = [
        {
            "user_id": uid,
            "item_id": iid,
            "event": evt,
            "ts": (start_dt + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        for uid, iid, evt, offset in events_rows
    ]
    return pd.DataFrame(formatted_rows)


def generate_synthetic_datasets(
    config: SyntheticDataConfig | None = None,
) -> GeneratedDatasets:
    """Generate reproducible synthetic users, items, and events DataFrames."""
    cfg = config or SyntheticDataConfig()
    rng = np.random.default_rng(cfg.random_seed)
    start_dt = datetime.strptime(cfg.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    users_df = generate_users(rng=rng, num_users=cfg.num_users, start_dt=start_dt)
    items_df = generate_items(rng=rng, num_items=cfg.num_items)
    events_df = generate_events(
        rng=rng,
        users_df=users_df,
        items_df=items_df,
        config=cfg,
        start_dt=start_dt,
    )
    return GeneratedDatasets(users=users_df, items=items_df, events=events_df)


def save_datasets(datasets: GeneratedDatasets, output_dir: Path) -> dict[str, Path]:
    """Write users.csv, items.csv, and events.csv to ``output_dir``."""
    ensure_directory(output_dir)
    paths = {
        "users": output_dir / "users.csv",
        "items": output_dir / "items.csv",
        "events": output_dir / "events.csv",
    }
    datasets.users.to_csv(paths["users"], index=False)
    datasets.items.to_csv(paths["items"], index=False)
    datasets.events.to_csv(paths["events"], index=False)
    return paths
