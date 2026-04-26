"""Seeded local borrower profiles for realistic simulator conversations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import dumps_json, loads_json


@dataclass(frozen=True, slots=True)
class DemoBorrowerProfile:
    """Local simulator borrower and debt account details."""

    conversation_id: str
    borrower_id: str
    full_name: str
    preferred_language: str
    zone: str
    dpd: int
    pos: float
    tos: float
    settlement_floor: float
    registered_mobile_last4: str
    aadhaar_last4: str
    metadata: dict[str, Any]


DEMO_BORROWERS: tuple[DemoBorrowerProfile, ...] = (
    DemoBorrowerProfile(
        conversation_id="aryan-pandey",
        borrower_id="borrower-aryan-pandey",
        full_name="Aryan Pandey",
        preferred_language="hinglish",
        zone="north",
        dpd=118,
        pos=84500,
        tos=103200,
        settlement_floor=62000,
        registered_mobile_last4="2387",
        aadhaar_last4="9573",
        metadata={"city": "Gurugram", "product": "personal_loan"},
    ),
    DemoBorrowerProfile(
        conversation_id="yash-pandey",
        borrower_id="borrower-yash-pandey",
        full_name="Yash Pandey",
        preferred_language="english",
        zone="west",
        dpd=76,
        pos=129750,
        tos=147900,
        settlement_floor=98000,
        registered_mobile_last4="9041",
        aadhaar_last4="4281",
        metadata={"city": "Mumbai", "product": "credit_card"},
    ),
    DemoBorrowerProfile(
        conversation_id="atman-soni",
        borrower_id="borrower-atman-soni",
        full_name="Atman Soni",
        preferred_language="hinglish",
        zone="west",
        dpd=142,
        pos=215000,
        tos=248500,
        settlement_floor=166000,
        registered_mobile_last4="6712",
        aadhaar_last4="7035",
        metadata={"city": "Ahmedabad", "product": "business_loan"},
    ),
    DemoBorrowerProfile(
        conversation_id="adya-soni",
        borrower_id="borrower-adya-soni",
        full_name="Adya Soni",
        preferred_language="english",
        zone="south",
        dpd=53,
        pos=58200,
        tos=64150,
        settlement_floor=43500,
        registered_mobile_last4="4509",
        aadhaar_last4="8146",
        metadata={"city": "Bengaluru", "product": "consumer_durable_loan"},
    ),
)

DEFAULT_DEMO_CONVERSATION_ID = DEMO_BORROWERS[0].conversation_id


class SQLiteDemoProfileStore:
    """SQLite-backed seeded borrower profile lookup for local runtime."""

    def __init__(self, db_path: str | Path) -> None:
        self._connection = connect_sqlite(db_path)

    def seed_defaults(self) -> None:
        """Insert or refresh the local demo borrower profiles."""
        for profile in DEMO_BORROWERS:
            self._connection.execute(
                """
                INSERT INTO demo_borrower_profiles (
                    conversation_id, borrower_id, full_name, preferred_language,
                    zone, dpd, pos, tos, settlement_floor, registered_mobile_last4,
                    aadhaar_last4, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    borrower_id = excluded.borrower_id,
                    full_name = excluded.full_name,
                    preferred_language = excluded.preferred_language,
                    zone = excluded.zone,
                    dpd = excluded.dpd,
                    pos = excluded.pos,
                    tos = excluded.tos,
                    settlement_floor = excluded.settlement_floor,
                    registered_mobile_last4 = excluded.registered_mobile_last4,
                    aadhaar_last4 = excluded.aadhaar_last4,
                    metadata_json = excluded.metadata_json
                """,
                _profile_row(profile),
            )
        self._connection.commit()

    def get(self, conversation_id: str) -> DemoBorrowerProfile | None:
        """Return a seeded profile for a conversation id, if present."""
        row = self._connection.execute(
            "SELECT * FROM demo_borrower_profiles WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return _profile_from_row(row) if row else None

    def upsert(self, profile: DemoBorrowerProfile) -> None:
        """Insert or update a single borrower profile."""
        self._connection.execute(
            """
            INSERT INTO demo_borrower_profiles (
                conversation_id, borrower_id, full_name, preferred_language,
                zone, dpd, pos, tos, settlement_floor, registered_mobile_last4,
                aadhaar_last4, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                borrower_id = excluded.borrower_id,
                full_name = excluded.full_name,
                preferred_language = excluded.preferred_language,
                zone = excluded.zone,
                dpd = excluded.dpd,
                pos = excluded.pos,
                tos = excluded.tos,
                settlement_floor = excluded.settlement_floor,
                registered_mobile_last4 = excluded.registered_mobile_last4,
                aadhaar_last4 = excluded.aadhaar_last4,
                metadata_json = excluded.metadata_json
            """,
            _profile_row(profile),
        )
        self._connection.commit()

    def list_conversation_ids(self) -> list[str]:
        """Return seeded conversation ids."""
        rows = self._connection.execute(
            "SELECT conversation_id FROM demo_borrower_profiles ORDER BY full_name ASC",
        ).fetchall()
        return [str(row["conversation_id"]) for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()


def _profile_row(profile: DemoBorrowerProfile) -> tuple[Any, ...]:
    return (
        profile.conversation_id,
        profile.borrower_id,
        profile.full_name,
        profile.preferred_language,
        profile.zone,
        profile.dpd,
        profile.pos,
        profile.tos,
        profile.settlement_floor,
        profile.registered_mobile_last4,
        profile.aadhaar_last4,
        dumps_json(profile.metadata),
    )


def _profile_from_row(row: Any) -> DemoBorrowerProfile:
    return DemoBorrowerProfile(
        conversation_id=str(row["conversation_id"]),
        borrower_id=str(row["borrower_id"]),
        full_name=str(row["full_name"]),
        preferred_language=str(row["preferred_language"]),
        zone=str(row["zone"]),
        dpd=int(row["dpd"]),
        pos=float(row["pos"]),
        tos=float(row["tos"]),
        settlement_floor=float(row["settlement_floor"]),
        registered_mobile_last4=str(row["registered_mobile_last4"]),
        aadhaar_last4=str(row["aadhaar_last4"]) if row["aadhaar_last4"] else "",
        metadata=dict(loads_json(row["metadata_json"]) or {}),
    )


_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh",
    "Ayaan", "Krishna", "Ishaan", "Rohan", "Kabir", "Shaurya", "Atharv",
    "Ananya", "Diya", "Myra", "Sara", "Aadhya", "Isha", "Kiara",
    "Riya", "Priya", "Neha", "Kavya", "Meera", "Pooja", "Nisha",
    "Rahul", "Amit", "Vikram", "Suresh", "Rajesh", "Deepak", "Manish",
]

_LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Singh", "Kumar", "Joshi",
    "Reddy", "Nair", "Iyer", "Mehta", "Shah", "Das", "Bose",
    "Rao", "Menon", "Choudhary", "Saxena", "Tiwari", "Mishra",
]

_ZONES_AND_CITIES: dict[str, list[str]] = {
    "north": ["Delhi", "Gurugram", "Noida", "Jaipur", "Lucknow", "Chandigarh"],
    "south": ["Bengaluru", "Chennai", "Hyderabad", "Kochi", "Coimbatore"],
    "west": ["Mumbai", "Pune", "Ahmedabad", "Surat", "Nagpur"],
    "east": ["Kolkata", "Bhubaneswar", "Patna", "Guwahati", "Ranchi"],
}

_PRODUCTS = [
    "personal_loan", "credit_card", "business_loan",
    "consumer_durable_loan", "two_wheeler_loan", "home_loan",
]

_LANGUAGES = ["english", "hinglish"]
DEFAULT_AADHAAR_LAST4 = "9573"


def generate_random_profile(conversation_id: str) -> DemoBorrowerProfile:
    """Create a realistic synthetic borrower profile for an unknown conversation."""
    first = random.choice(_FIRST_NAMES)
    last = random.choice(_LAST_NAMES)
    full_name = f"{first} {last}"
    zone = random.choice(list(_ZONES_AND_CITIES))
    city = random.choice(_ZONES_AND_CITIES[zone])

    pos = round(random.uniform(15_000, 350_000), -2)
    tos = round(pos * random.uniform(1.10, 1.30), -2)
    settlement_floor = round(pos * random.uniform(0.60, 0.80), -2)
    dpd = random.randint(30, 180)

    return DemoBorrowerProfile(
        conversation_id=conversation_id,
        borrower_id=f"borrower-{conversation_id}",
        full_name=full_name,
        preferred_language=random.choice(_LANGUAGES),
        zone=zone,
        dpd=dpd,
        pos=pos,
        tos=tos,
        settlement_floor=settlement_floor,
        registered_mobile_last4=f"{random.randint(0, 9999):04d}",
        aadhaar_last4=DEFAULT_AADHAAR_LAST4,
        metadata={"city": city, "product": random.choice(_PRODUCTS)},
    )
