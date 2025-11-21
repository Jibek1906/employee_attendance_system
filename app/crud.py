from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from datetime import datetime, date, timedelta
from app.utils import get_bishkek_time
from typing import List, Optional, Dict, Any
import json
from app.models import Employee, EmployeeDayRecord, Workspace, PresenceLog, SystemSettings
from app.schemas import EmployeeCreate, EmployeeUpdate, WorkspaceCreate

def generate_employee_number(db: Session) -> str:
   """Автогенерация табельного номера"""
   prefix_setting = db.query(SystemSettings).filter(SystemSettings.key == "employee_number_prefix").first()
   digits_setting = db.query(SystemSettings).filter(SystemSettings.key == "employee_number_digits").first()
 
   prefix = prefix_setting.value if prefix_setting else "EMP"
   digits = int(digits_setting.value) if digits_setting else 3
   last_employee = db.query(Employee).order_by(desc(Employee.id)).first()
 
   if not last_employee or not last_employee.employee_number:
       return f"{prefix}1".zfill(len(prefix) + digits)
 
   try:
       last_num_str = last_employee.employee_number.replace(prefix, "")
       last_num = int(last_num_str) if last_num_str.isdigit() else 0
       new_num = last_num + 1
       return f"{prefix}{new_num}".zfill(len(prefix) + digits)
   except:
       count = db.query(func.count(Employee.id)).scalar()
       return f"{prefix}{count + 1}".zfill(len(prefix) + digits)

def create_employee(db: Session, employee: EmployeeCreate) -> Employee:
   """Создать нового сотрудника"""
   employee_data = employee.model_dump()
 
   if not employee_data.get("employee_number"):
       employee_data["employee_number"] = generate_employee_number(db)
 
   db_employee = Employee(**employee_data)
   db.add(db_employee)
   db.commit()
   db.refresh(db_employee)
   return db_employee

def get_employee(db: Session, employee_id: int) -> Optional[Employee]:
   """Получить сотрудника по ID"""
   return db.query(Employee).filter(Employee.id == employee_id).first()

def get_employees(db: Session, skip: int = 0, limit: int = 100, active_only: bool = True) -> List[Employee]:
   """Получить список сотрудников"""
   query = db.query(Employee)
   if active_only:
       query = query.filter(Employee.is_active == True)
   return query.offset(skip).limit(limit).all()

def update_employee(db: Session, employee_id: int, employee: EmployeeUpdate) -> Optional[Employee]:
   """Обновить данные сотрудника"""
   db_employee = get_employee(db, employee_id)
   if not db_employee:
       return None
 
   update_data = employee.model_dump(exclude_unset=True)
   for key, value in update_data.items():
       setattr(db_employee, key, value)
 
   db.commit()
   db.refresh(db_employee)
   return db_employee

def delete_employee(db: Session, employee_id: int) -> bool:
   """Удалить сотрудника (мягкое удаление)"""
   db_employee = get_employee(db, employee_id)
   if not db_employee:
       return False
 
   db_employee.is_active = False
   db.commit()
   return True

def create_workspace(db: Session, workspace: WorkspaceCreate) -> Workspace:
   """Создать рабочую зону"""
   db_workspace = Workspace(**workspace.model_dump())
   db.add(db_workspace)
   db.commit()
   db.refresh(db_workspace)
   return db_workspace

def get_workspaces(db: Session, active_only: bool = True) -> List[Workspace]:
   """Получить список рабочих зон"""
   query = db.query(Workspace)
   if active_only:
       query = query.filter(Workspace.is_active == True)
   return query.all()

def get_workspace(db: Session, workspace_id: int) -> Optional[Workspace]:
   """Получить зону по ID"""
   return db.query(Workspace).filter(Workspace.id == workspace_id).first()

def update_workspace(db: Session, workspace_id: int, workspace_data: Dict) -> Optional[Workspace]:
   """Обновить рабочую зону"""
   db_workspace = get_workspace(db, workspace_id)
   if not db_workspace:
       return None
 
   for key, value in workspace_data.items():
       if hasattr(db_workspace, key):
           setattr(db_workspace, key, value)
 
   db.commit()
   db.refresh(db_workspace)
   return db_workspace

def delete_workspace(db: Session, workspace_id: int) -> bool:
   """Удалить рабочую зону"""
   db_workspace = get_workspace(db, workspace_id)
   if not db_workspace:
       return False
 
   db_workspace.is_active = False
   db.commit()
   return True

def create_presence_log(
   db: Session,
   employee_id: int,
   status: str,
   position_x: Optional[int] = None,
   position_y: Optional[int] = None,
   confidence: Optional[float] = None,
   recognition_method: Optional[str] = None,
   face_angle: Optional[str] = None
) -> PresenceLog:
   """Создать лог присутствия"""
   log = PresenceLog(
       employee_id=employee_id,
       status=status,
       position_x=position_x,
       position_y=position_y,
       confidence=confidence,
       recognition_method=recognition_method,
       face_angle=face_angle
   )
   db.add(log)
   db.commit()
   db.refresh(log)
 
   update_day_record_on_status_change(db, employee_id, status, log.timestamp)
 
   return log

def get_presence_logs(
   db: Session,
   employee_id: Optional[int] = None,
   start_date: Optional[datetime] = None,
   end_date: Optional[datetime] = None
) -> List[PresenceLog]:
   """Получить логи присутствия"""
   query = db.query(PresenceLog)
 
   if employee_id:
       query = query.filter(PresenceLog.employee_id == employee_id)
   if start_date:
       query = query.filter(PresenceLog.timestamp >= start_date)
   if end_date:
       query = query.filter(PresenceLog.timestamp <= end_date)
 
   return query.order_by(desc(PresenceLog.timestamp)).all()

def get_or_create_day_record(db: Session, employee_id: int, work_date: date) -> EmployeeDayRecord:
   """Получить или создать запись дня"""
   record = db.query(EmployeeDayRecord).filter(
       EmployeeDayRecord.employee_id == employee_id,
       EmployeeDayRecord.work_date == work_date
   ).first()
 
   if not record:
       record = EmployeeDayRecord(
           employee_id=employee_id,
           work_date=work_date,
           sessions=[],
           total_present_minutes=0,
           total_away_minutes=0,
           current_status="absent"
       )
       db.add(record)
       db.commit()
       db.refresh(record)
 
   return record

def update_day_record_on_status_change(
   db: Session,
   employee_id: int,
   new_status: str,
   timestamp: datetime
):
   """Обновить запись дня при изменении статуса"""
   work_date = timestamp.date()
   record = get_or_create_day_record(db, employee_id, work_date)
 
   old_status = record.current_status
   sessions = record.sessions if record.sessions else []
 
   if old_status != new_status:
       if old_status != "absent" and sessions:
           for session in reversed(sessions):
               if session.get("end") is None:
                   session["end"] = timestamp.isoformat()
                 
                   start_time = datetime.fromisoformat(session["start"])
                   duration = int((timestamp - start_time).total_seconds() / 60)
                   session["duration_minutes"] = duration
                 
                   if session["status"] == "present":
                       record.total_present_minutes += duration
                   elif session["status"] == "away":
                       record.total_away_minutes += duration
                 
                   break
     
       if new_status != "absent":
           sessions.append({
               "status": new_status,
               "start": timestamp.isoformat(),
               "end": None,
               "duration_minutes": 0
           })
     
       record.current_status = new_status
       record.last_seen = timestamp
     
       if new_status == "present" and record.first_arrival is None:
           record.first_arrival = timestamp
     
       if new_status == "absent":
           record.last_departure = timestamp
   else:
       record.last_seen = timestamp
 
   record.sessions = sessions
   record.last_update = timestamp
 
   db.commit()
   db.refresh(record)

def get_day_record(db: Session, employee_id: int, work_date: date) -> Optional[EmployeeDayRecord]:
   """Получить запись дня"""
   return db.query(EmployeeDayRecord).filter(
       EmployeeDayRecord.employee_id == employee_id,
       EmployeeDayRecord.work_date == work_date
   ).first()

def get_employee_history(
   db: Session,
   employee_id: int,
   start_date: date,
   end_date: date
) -> List[EmployeeDayRecord]:
   """Получить историю посещений"""
   return db.query(EmployeeDayRecord).filter(
       EmployeeDayRecord.employee_id == employee_id,
       EmployeeDayRecord.work_date >= start_date,
       EmployeeDayRecord.work_date <= end_date
   ).order_by(desc(EmployeeDayRecord.work_date)).all()

def get_current_status(db: Session) -> Dict[str, Any]:
   """Получить текущий статус всех сотрудников"""
   today = date.today()
   employees = get_employees(db, active_only=True)
 
   present_count = 0
   away_count = 0
   absent_count = 0
   employee_statuses = []
 
   for emp in employees:
       record = get_day_record(db, emp.id, today)
     
       if record:
           status = record.current_status
           total_present = record.total_present_minutes
         
           if status in ["present", "away"] and record.last_seen:
               now_utc = datetime.utcnow()
               last_seen = record.last_seen
               if last_seen.tzinfo is not None:
                   last_seen = last_seen.astimezone(pytz.utc).replace(tzinfo=None)
               current_minutes = int((now_utc - last_seen).total_seconds() / 60)
               if status == "present":
                   total_present += current_minutes
         
           if status == "present":
               present_count += 1
           elif status == "away":
               away_count += 1
           else:
               absent_count += 1
         
           workspace_name = None
           if emp.workspace_id:
               workspace = get_workspace(db, emp.workspace_id)
               workspace_name = workspace.name if workspace else None
         
           employee_statuses.append({
               "employee_id": emp.id,
               "employee_name": emp.name,
               "employee_number": emp.employee_number,
               "position": emp.position,
               "department": emp.department,
               "status": status,
               "workspace_id": emp.workspace_id,
               "workspace_name": workspace_name,
               "total_present_minutes": total_present,
               "total_away_minutes": record.total_away_minutes,
               "last_seen": record.last_seen,
               "first_arrival": record.first_arrival,
               "last_departure": record.last_departure,
               "sessions": record.sessions
           })
       else:
           absent_count += 1
           employee_statuses.append({
               "employee_id": emp.id,
               "employee_name": emp.name,
               "employee_number": emp.employee_number,
               "position": emp.position,
               "department": emp.department,
               "status": "absent",
               "workspace_id": emp.workspace_id,
               "workspace_name": None,
               "total_present_minutes": 0,
               "total_away_minutes": 0,
               "last_seen": None,
               "first_arrival": None,
               "last_departure": None,
               "sessions": []
           })
 
   return {
       "date": today,
       "present_count": present_count,
       "away_count": away_count,
       "absent_count": absent_count,
       "employees": employee_statuses
   }
 
def update_employee(db: Session, employee_id: int, employee_data: dict) -> Optional[Employee]:
   """Обновить данные сотрудника"""
   db_employee = get_employee(db, employee_id)
   if not db_employee:
       return None
 
   for key, value in employee_data.items():
       if hasattr(db_employee, key) and value is not None:
           setattr(db_employee, key, value)
 
   db_employee.updated_at = datetime.utcnow()
   db.commit()
   db.refresh(db_employee)
   return db_employee

def delete_employee(db: Session, employee_id: int) -> bool:
   """Удалить сотрудника (мягкое удаление)"""
   db_employee = get_employee(db, employee_id)
   if not db_employee:
       return False
 
   db_employee.is_active = False
   db_employee.updated_at = datetime.utcnow()
   db.commit()
   return True

def get_employee_by_number(db: Session, employee_number: str) -> Optional[Employee]:
   """Получить сотрудника по табельному номеру"""
   return db.query(Employee).filter(Employee.employee_number == employee_number).first()