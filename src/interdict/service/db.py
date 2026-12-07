"""PostgreSQL schema and session handling (SQLite is supported for tests)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    customer_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(64))
    age_band: Mapped[int] = mapped_column(Integer)
    vulnerable: Mapped[bool] = mapped_column(Boolean)
    tenure_start: Mapped[float] = mapped_column(Float)  # Unix seconds


class Payee(Base):
    """Directory of receiving accounts, standing in for an external payee intelligence service."""

    __tablename__ = "payees"
    payee_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


class CustomerStateRow(Base):
    __tablename__ = "customer_state"
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.customer_id"), primary_key=True)
    state: Mapped[dict] = mapped_column(JSONType)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PayeeStateRow(Base):
    __tablename__ = "payee_state"
    payee_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    state: Mapped[dict] = mapped_column(JSONType)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Decision(Base):
    """One row per scored payment: the audit record of what was decided and why."""

    __tablename__ = "decisions"
    decision_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    payment_id: Mapped[str] = mapped_column(String(64), unique=True)
    customer_id: Mapped[str] = mapped_column(String(16), index=True)
    payee_id: Mapped[str] = mapped_column(String(16), index=True)
    event_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    amount: Mapped[float] = mapped_column(Numeric(14, 2))
    request: Mapped[dict] = mapped_column(JSONType)
    features: Mapped[list] = mapped_column(JSONType)
    raw_score: Mapped[float] = mapped_column(Float)
    probability: Mapped[float] = mapped_column(Float)
    typology_probs: Mapped[dict] = mapped_column(JSONType)
    likely_typology: Mapped[str] = mapped_column(String(24))
    action: Mapped[str] = mapped_column(String(8), index=True)
    expected_costs: Mapped[dict] = mapped_column(JSONType)
    priority: Mapped[float] = mapped_column(Float)  # expected cost avoided versus allowing
    reasons: Mapped[list] = mapped_column(JSONType)
    warning_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    risk_floor_applied: Mapped[bool] = mapped_column(Boolean, default=False)
    capacity_downgraded: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str] = mapped_column(String(48))
    latency_ms: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), index=True)
    review_outcome: Mapped[str | None] = mapped_column(String(16), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_decisions_action_status_ts", "action", "status", "event_ts"),)


class Outcome(Base):
    """Confirmed scam reports, which arrive days or weeks after the payment."""

    __tablename__ = "outcomes"
    payment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    is_scam: Mapped[bool] = mapped_column(Boolean)
    typology: Mapped[str | None] = mapped_column(String(24), nullable=True)
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    source: Mapped[str] = mapped_column(String(24))


class MonitoringSnapshot(Base):
    __tablename__ = "monitoring_snapshots"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[str] = mapped_column(String(48))
    payload: Mapped[dict] = mapped_column(JSONType)


def postgres_connect_args(url: str) -> dict:
    if "-pooler." in (make_url(url).host or ""):
        # Neon's pooled endpoint runs PgBouncer in transaction mode, so a session setting or a
        # prepared statement may not carry over to the next transaction. Skip both: the API converts
        # every timestamp to UTC itself and names UTC in the one query that groups by day.
        return {"prepare_threshold": None}
    return {"options": "-c timezone=UTC"}


def make_engine(url: str, pool_size: int = 10) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - trivial
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return engine
    return create_engine(
        url,
        pool_size=pool_size,
        max_overflow=pool_size,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args=postgres_connect_args(url),
    )


class Database:
    def __init__(self, url: str, pool_size: int = 10) -> None:
        self.url = url
        self.engine = make_engine(url, pool_size)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    @property
    def is_postgres(self) -> bool:
        return self.engine.dialect.name == "postgresql"

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self.sessions()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
