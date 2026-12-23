"""PostgreSQL persistence. Training continues to read only the supplied ZIP."""
import os

from dotenv import load_dotenv
from sqlalchemy import (
    URL, BigInteger, CheckConstraint, Column, DateTime, Double, Identity,
    Integer, MetaData, String, Table, create_engine, func, select,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import NullPool
from data import X, df, root

load_dotenv(root / ".env", interpolate=False)
engine = create_engine(
    URL.create(
        "postgresql+psycopg2",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
    ),
    pool_pre_ping=True,
    hide_parameters=True,
    connect_args={"connect_timeout": 5},
)
metadata = MetaData()


def measurements():
    return [Column(name, Double, nullable=False) for name in X.columns]


dataset = Table(
    "wdbc_dataset", metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=False),
    Column("diagnosis", String(1), nullable=False),
    *measurements(),
    CheckConstraint("diagnosis IN ('B', 'M')"),
)

observations = Table(
    "new_observations", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    *measurements(),
    Column("predicted_classification", String(9), nullable=False),
    Column("model_probability", Double, nullable=False, comment="P(malignant)"),
    Column("assigned_cluster", Integer, nullable=False),
    Column("anomaly_score", Double, nullable=False),
    Column("submitted_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("predicted_classification IN ('Benign', 'Malignant')"),
    CheckConstraint("model_probability BETWEEN 0 AND 1"),
)


def ensure_database():
    """Only bootstrap the named app database, never another configured database."""
    if engine.url.database != "oncolens_db":
        raise RuntimeError("DB_NAME must be oncolens_db.")
    # PostgreSQL requires CREATE DATABASE outside a transaction.
    maintenance = create_engine(
        engine.url.set(database="postgres"),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )
    with maintenance.connect() as conn:
        check = "SELECT 1 FROM pg_database WHERE datname = 'oncolens_db'"
        if conn.exec_driver_sql(check).scalar():
            return
        try:
            conn.exec_driver_sql("CREATE DATABASE oncolens_db")
        except DBAPIError as exc:
            # A concurrent startup may have created it after the first check.
            if getattr(exc.orig, "pgcode", None) not in {"42P04", "23505"}:
                raise
            if not conn.exec_driver_sql(check).scalar():
                raise


def initialize():
    """Seed missing IDs without overwriting or duplicating the source data."""
    ensure_database()
    with engine.begin() as conn:
        metadata.create_all(conn)
        expected = df.sort_values("id").to_dict("records")
        existing = set(conn.scalars(select(dataset.c.id)))
        missing = [row for row in expected if row["id"] not in existing]
        if missing:
            conn.execute(insert(dataset).on_conflict_do_nothing(index_elements=["id"]), missing)
        stored = conn.execute(select(dataset).order_by(dataset.c.id)).mappings().all()
        if stored != expected:
            raise RuntimeError("wdbc_dataset differs from the original WDBC archive.")


def save_observation(values, result):
    record = dict(zip(X.columns, values, strict=True))
    record.update(
        predicted_classification=result["label"],
        model_probability=result["probability"],
        assigned_cluster=result["group"],
        anomaly_score=result["score"],
    )
    with engine.begin() as conn:
        return conn.scalar(observations.insert().returning(observations.c.id), record)


if __name__ == "__main__":
    initialize()
    with engine.connect() as connection:
        print("Verified WDBC rows:", connection.scalar(select(func.count()).select_from(dataset)))

