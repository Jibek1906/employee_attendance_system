from pydantic import BaseModel, EmailStr, Field
from pydantic import BaseModel, EmailStr, Field
from datetime import datetime, date
from typing import List, Optional, Dict, Any

class EmployeeBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    workspace_id: Optional[int] = None

class EmployeeCreate(EmployeeBase):
    pass

class EmployeeUpdate(BaseModel):
   name: Optional[str] = None
   employee_number: Optional[str] = None
   position: Optional[str] = None
   department: Optional[str] = None
   email: Optional[EmailStr] = None
   phone: Optional[str] = None
   workspace_id: Optional[int] = None
   is_active: Optional[bool] = None
   face_encodings: Optional[str] = None
   body_encodings: Optional[str] = None
   photo_url: Optional[str] = None

class Employee(EmployeeBase):
   id: int
   photo_url: Optional[str] = None
   created_at: datetime
   updated_at: datetime

   class Config:
       from_attributes = True

class WorkspaceBase(BaseModel):
   name: str = Field(..., min_length=1, max_length=255)
   description: Optional[str] = None
   bbox_x: int = Field(..., ge=0)
   bbox_y: int = Field(..., ge=0)
   bbox_width: int = Field(..., gt=0)
   bbox_height: int = Field(..., gt=0)
   color: str = "#00FF00"
   is_active: bool = True

class WorkspaceCreate(WorkspaceBase):
   pass

class WorkspaceUpdate(BaseModel):
   name: Optional[str] = None
   description: Optional[str] = None
   bbox_x: Optional[int] = None
   bbox_y: Optional[int] = None
   bbox_width: Optional[int] = None
   bbox_height: Optional[int] = None
   color: Optional[str] = None
   is_active: Optional[bool] = None

class Workspace(WorkspaceBase):
   id: int
   created_at: datetime
   updated_at: datetime

   class Config:
       from_attributes = True

class PresenceLogBase(BaseModel):
   employee_id: int
   status: str
   position_x: Optional[int] = None
   position_y: Optional[int] = None
   confidence: Optional[float] = None
   recognition_method: Optional[str] = None
   face_angle: Optional[str] = None

class PresenceLogCreate(PresenceLogBase):
   pass

class PresenceLog(PresenceLogBase):
   id: int
   timestamp: datetime

   class Config:
       from_attributes = True

class WorkSession(BaseModel):
   """Рабочая сессия"""
   status: str
   start: str
   end: Optional[str] = None
   duration_minutes: int = 0

class DayRecordBase(BaseModel):
   employee_id: int
   work_date: date
   sessions: List[Dict[str, Any]] = []
   total_present_minutes: int = 0
   total_away_minutes: int = 0
   current_status: str = "absent"

class DayRecord(DayRecordBase):
   id: int
   last_seen: Optional[datetime] = None
   first_arrival: Optional[datetime] = None
   last_departure: Optional[datetime] = None
   last_update: datetime
   created_at: datetime

   class Config:
       from_attributes = True

class EmployeeStatus(BaseModel):
   """Текущий статус сотрудника"""
   employee_id: int
   employee_name: str
   employee_number: str
   position: Optional[str] = None
   department: Optional[str] = None
   status: str
   workspace_id: Optional[int] = None
   workspace_name: Optional[str] = None
   total_present_minutes: int
   total_away_minutes: int
   last_seen: Optional[datetime] = None
   first_arrival: Optional[datetime] = None
   last_departure: Optional[datetime] = None
   sessions: List[Dict[str, Any]]

class CurrentStatusResponse(BaseModel):
   """Ответ с текущим статусом"""
   date: date
   present_count: int
   away_count: int
   absent_count: int
   employees: List[EmployeeStatus]

class SuccessResponse(BaseModel):
   success: bool = True
   message: str
   data: Optional[Dict[str, Any]] = None

class ErrorResponse(BaseModel):
   success: bool = False
   error: str
   details: Optional[str] = None