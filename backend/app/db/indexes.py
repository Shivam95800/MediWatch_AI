"""MongoDB collection and index initialization matching docs/02_architecture.md."""

from __future__ import annotations

import logging

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING

logger = logging.getLogger("mediwatch.db.indexes")


async def ensure_indexes(db: AsyncIOMotorDatabase, vitals_retention_days: int = 30) -> None:
    """Create collections (including time-series `vitals`) and required indexes idempotently."""
    existing_collections = set(await db.list_collection_names())

    # Create `vitals` as a native MongoDB time-series collection if absent.
    if "vitals" not in existing_collections:
        expire_seconds = vitals_retention_days * 86400
        await db.create_collection(
            "vitals",
            timeseries={
                "timeField": "timestamp",
                "metaField": "metadata",
                "granularity": "seconds",
            },
            expireAfterSeconds=expire_seconds,
        )
        logger.info("created_vitals_timeseries_collection", extra={"ttl_seconds": expire_seconds})

    # patients
    await db["patients"].create_index([("patient_code", ASCENDING)], unique=True, name="uniq_code")
    await db["patients"].create_index(
        [("status", ASCENDING), ("ward", ASCENDING), ("created_at", DESCENDING)],
        name="idx_status_ward_created",
    )

    # vitals (time-series)
    await db["vitals"].create_index(
        [("metadata.patient_id", ASCENDING), ("timestamp", DESCENDING)],
        name="idx_vitals_patient_time",
    )

    # predictions
    await db["predictions"].create_index(
        [("patient_id", ASCENDING), ("model_name", ASCENDING), ("timestamp", DESCENDING)],
        name="idx_pred_patient_model_time",
    )
    await db["predictions"].create_index(
        [("model_name", ASCENDING), ("model_version", ASCENDING), ("timestamp", DESCENDING)],
        name="idx_pred_model_version_time",
    )

    # anomalies
    await db["anomalies"].create_index(
        [("patient_id", ASCENDING), ("timestamp", DESCENDING)],
        name="idx_anom_patient_time",
    )
    await db["anomalies"].create_index(
        [("is_anomaly", ASCENDING), ("timestamp", DESCENDING)],
        name="idx_anom_flag_time",
    )

    # alerts
    await db["alerts"].create_index(
        [("status", ASCENDING), ("severity", ASCENDING), ("triggered_at", DESCENDING)],
        name="idx_alerts_status_sev_time",
    )
    await db["alerts"].create_index(
        [("patient_id", ASCENDING), ("dedupe_key", ASCENDING), ("triggered_at", DESCENDING)],
        name="idx_alerts_dedupe_lookup",
    )

    # model_registry
    await db["model_registry"].create_index(
        [("model_name", ASCENDING), ("version", ASCENDING)],
        unique=True,
        name="uniq_model_version",
    )
    await db["model_registry"].create_index(
        [("model_name", ASCENDING), ("is_active", ASCENDING)],
        name="idx_model_active",
    )

    # users (optional auth, collection created lazily if ever used)
    await db["users"].create_index([("email", ASCENDING)], unique=True, name="uniq_user_email")

    logger.info("mongo_indexes_ensured")
