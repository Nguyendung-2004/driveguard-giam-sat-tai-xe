from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user
from app.models import User
from app.schemas.auth import ChangePasswordIn, LoginIn
from app.security import create_access_token, hash_password, verify_password
from app.services.serializers import user_out
from app.utils import ensure_password, http_error, now_local

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login")
def login(body: LoginIn, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(body.password, user.password_hash):
        raise http_error(401, "Email hoặc mật khẩu không đúng")
    if not user.is_active:
        raise http_error(403, "Tài khoản đã bị khóa")
    token = create_access_token(user.id, user.role)
    return {"access_token": token, "token_type": "bearer", "user": user_out(user)}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return user_out(user)


@router.post("/change-password")
def change_password(
    body: ChangePasswordIn,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(body.current_password, user.password_hash):
        raise http_error(400, "Mật khẩu hiện tại không đúng")
    ensure_password(body.new_password, "Mật khẩu mới phải có ít nhất 6 ký tự")
    user.password_hash = hash_password(body.new_password)
    user.updated_at = now_local()
    db.commit()
    return {"message": "Đổi mật khẩu thành công"}
