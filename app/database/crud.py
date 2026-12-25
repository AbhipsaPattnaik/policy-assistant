"""Database CRUD operations for the Company Policy Assistant."""

from sqlalchemy.orm import Session

from app.database.models import (
    Department,
    Position,
    Employee,
    HRRequest,
    EmailRecord,
)


# ==========================================
# EMPLOYEE OPERATIONS
# ==========================================

def create_employee(
    db: Session,
    full_name: str,
    email: str,
    password_hash: str,
    department_id: int,
    position_id: int,
):
    """Register a new employee."""

    employee = Employee(
        full_name=full_name,
        email=email,
        password_hash=password_hash,
        department_id=department_id,
        position_id=position_id,
    )

    db.add(employee)
    db.commit()
    db.refresh(employee)

    return employee


def get_employee_by_email(db: Session, email: str):
    """Find an employee using their email."""

    return (
        db.query(Employee)
        .filter(Employee.email == email)
        .first()
    )


def get_employee_by_id(db: Session, employee_id: int):
    """Find an employee using their ID."""

    return (
        db.query(Employee)
        .filter(Employee.employee_id == employee_id)
        .first()
    )


def get_all_departments(db: Session):
    """Retrieve all departments."""

    return db.query(Department).all()


def get_all_positions(db: Session):
    """Retrieve all positions."""

    return db.query(Position).all()


# ==========================================
# HR REQUEST OPERATIONS
# ==========================================

def create_hr_request(
    db: Session,
    employee_id: int,
    request_type: str,
    request_details: str,
):
    """Save a new HR request."""

    request = HRRequest(
        employee_id=employee_id,
        request_type=request_type,
        request_details=request_details,
        status="Pending",
    )

    db.add(request)
    db.commit()
    db.refresh(request)

    return request


def get_employee_requests(db: Session, employee_id: int):
    """Retrieve all HR requests submitted by an employee."""

    return (
        db.query(HRRequest)
        .filter(HRRequest.employee_id == employee_id)
        .order_by(HRRequest.created_at.desc())
        .all()
    )


def update_request_status(
    db: Session,
    request_id: int,
    status: str,
):
    """Update the status of an HR request."""

    request = (
        db.query(HRRequest)
        .filter(HRRequest.request_id == request_id)
        .first()
    )

    if request is None:
        return None

    request.status = status
    db.commit()
    db.refresh(request)

    return request


# ==========================================
# EMAIL RECORD OPERATIONS
# ==========================================

def create_email_record(
    db: Session,
    request_id: int,
    recipient: str,
    subject: str,
    email_body: str,
):
    """Save an email draft."""

    email = EmailRecord(
        request_id=request_id,
        recipient=recipient,
        subject=subject,
        email_body=email_body,
        approval_status="Pending",
    )

    db.add(email)
    db.commit()
    db.refresh(email)

    return email


def update_email_approval_status(
    db: Session,
    email_id: int,
    approval_status: str,
    sent_at: str | None = None,
):
    """Update email approval and sending status."""

    email = (
        db.query(EmailRecord)
        .filter(EmailRecord.email_id == email_id)
        .first()
    )

    if email is None:
        return None

    email.approval_status = approval_status

    if sent_at is not None:
        email.sent_at = sent_at

    db.commit()
    db.refresh(email)

    return email


def get_request_emails(db: Session, request_id: int):
    """Retrieve email records for an HR request."""

    return (
        db.query(EmailRecord)
        .filter(EmailRecord.request_id == request_id)
        .all()
    )