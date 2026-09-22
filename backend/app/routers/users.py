from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.deps import require_admin
from app.models import Driver, User
from app.schemas.users import UserCreateIn, UserStatusIn, UserUpdateIn
from app.security import hash_password
from app.services.queries import count_rows
from app.services.serializers import user_out
from app.utils import ensure_password, http_error, normalize_email, normalize_page, now_local, page_response

router = APIRouter(prefix="/api/users", tags=["users"])


def load_user(db: Session, user_id: int) -> User:
    user = db.scalar(select(User).options(selectinload(User.driver)).where(User.id == user_id))
    if user is None:
        raise http_error(404, "Không tìm thấy người dùng")
    return user


def link_driver_profile(db: Session, user: User, driver_id: Optional[int]) -> None:
    if driver_id is None:
        raise http_error(400, "Tài khoản tài xế phải liên kết với một hồ sơ tài xế")
    driver = db.get(Driver, driver_id)
    if driver is None:
        raise http_error(404, "Không tìm thấy tài xế")
    if driver.user_id is not None and driver.user_id != user.id:
        raise http_error(409, "Hồ sơ tài xế đã có tài khoản đăng nhập")
    driver.user_id = user.id


@router.get("")
def list_users(
    q: Optional[str] = None,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
    page: int = Query(1),
    size: int = Query(20),
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    page, size = normalize_page(page, size)
    query = select(User)
    if q and q.strip():
        keyword = f"%{q.strip()}%"
        query = query.where(or_(User.full_name.like(keyword), User.email.like(keyword)))
    if role:
        query = query.where(User.role == role)
    if is_active is not None:
        query = query.where(User.is_active == is_active)
    total = count_rows(db, query)
    users = db.scalars(
        query.options(selectinload(User.driver)).order_by(User.id).offset((page - 1) * size).limit(size)
    ).all()
    return page_response([user_out(user) for user in users], total, page, size)


@router.post("", status_code=201)
def create_user(body: UserCreateIn, _: User = Depends(require_admin), db: Session = Depends(get_db)):
    email = normalize_email(body.email)
    ensure_password(body.password)
    if db.scalar(select(User.id).where(User.email == email)) is not None:
        raise http_error(409, "Email đã được sử dụng")
    timestamp = now_local()
    user = User(
        full_name=body.full_name,
        email=email,
        password_hash=hash_password(body.password),
        phone=body.phone,
        role=body.role,
        is_active=True,
        created_at=timestamp,
        updated_at=timestamp,
    )
    db.add(user)
    db.flush()
    if body.role == "driver":
        link_driver_profile(db, user, body.driver_id)
    db.commit()
    return user_out(load_user(db, user.id))


@router.put("/{user_id}")
def update_user(
    user_id: int,
    body: UserUpdateIn,
    current: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = load_user(db, user_id)
    data = body.model_dump(exclude_unset=True)
    new_role = data.get("role") or user.role
    if user.id == current.id and new_role != user.role:
        raise http_error(400, "Không thể tự thay đổi vai trò của chính mình")
    if "full_name" in data and data["full_name"] is not None:
        user.full_name = data["full_name"]
    if "phone" in data:
        user.phone = data["phone"]
    if new_role == "driver":
        if user.driver is None:
            link_driver_profile(db, user, data.get("driver_id"))
    elif user.driver is not None:
        user.driver.user_id = None
    user.role = new_role
    user.updated_at = now_local()
    db.commit()
    db.expire_all()
    return user_out(load_user(db, user.id))


@router.patch("/{user_id}/status")
def update_user_status(
    user_id: int,
    body: UserStatusIn,
    current: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = load_user(db, user_id)
    if user.id == current.id and not body.is_active:
        raise http_error(400, "Không thể tự khóa tài khoản của chính mình")
    user.is_active = body.is_active
    user.updated_at = now_local()
    db.commit()
    return user_out(load_user(db, user.id))
