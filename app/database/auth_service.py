"""Employee registration and login services."""

from sqlalchemy.orm import Session

from app.auth import hash_password, verify_password
from app.database import crud


def register_employee(
    db: Session,
    full_name: str,
    email: str,
    password: str,
    department_id: int,
    position_id: int,
):
    # Check whether the email is already registered.
    existing_employee = crud.get_employee_by_email(db, email)

    if existing_employee:
        return None

    # Hash the password before storing it.
    hashed_password = hash_password(password)

    # Create the employee in the database.
    employee = crud.create_employee(
        db=db,
        full_name=full_name,
        email=email,
        password_hash=hashed_password,
        department_id=department_id,
        position_id=position_id,
    )

    return employee


def login_employee(db: Session, email: str, password: str):
    # Find the employee using their email.
    employee = crud.get_employee_by_email(db, email)

    if employee is None:
        return None

    # Verify the entered password.
    if not verify_password(password, employee.password_hash):
        return None

    return employee