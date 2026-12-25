"""SQLAlchemy models for the Company Policy Assistant."""

from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    ForeignKey,
)
from sqlalchemy.orm import relationship

from app.database.database import Base


class Department(Base):
    __tablename__ = "departments"

    department_id = Column(Integer, primary_key=True, autoincrement=True)
    department_name = Column(String, nullable=False, unique=True)

    employees = relationship("Employee", back_populates="department")


class Position(Base):
    __tablename__ = "positions"

    position_id = Column(Integer, primary_key=True, autoincrement=True)
    position_name = Column(String, nullable=False, unique=True)

    employees = relationship("Employee", back_populates="position")


class Employee(Base):
    __tablename__ = "employees"

    employee_id = Column(Integer, primary_key=True, autoincrement=True)
    full_name = Column(String, nullable=False)
    email = Column(String, nullable=False, unique=True)
    password_hash = Column(String, nullable=False)

    department_id = Column(
        Integer,
        ForeignKey("departments.department_id"),
        nullable=False,
    )

    position_id = Column(
        Integer,
        ForeignKey("positions.position_id"),
        nullable=False,
    )

    created_at = Column(String)

    department = relationship("Department", back_populates="employees")
    position = relationship("Position", back_populates="employees")
    requests = relationship("HRRequest", back_populates="employee")


class HRRequest(Base):
    __tablename__ = "hr_requests"

    request_id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(Integer, ForeignKey("employees.employee_id"), nullable=False)
    request_type = Column(String, nullable=False)
    request_details = Column(Text, nullable=False)
    status = Column(String, default="Pending")
    created_at = Column(String)

    employee = relationship("Employee", back_populates="requests")
    email_records = relationship("EmailRecord", back_populates="request")


class EmailRecord(Base):
    __tablename__ = "email_records"

    email_id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(Integer, ForeignKey("hr_requests.request_id"), nullable=False)
    recipient = Column(String, nullable=False)
    subject = Column(String, nullable=False)
    email_body = Column(Text, nullable=False)
    approval_status = Column(String, default="Pending")
    sent_at = Column(String)

    request = relationship("HRRequest", back_populates="email_records")