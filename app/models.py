from sqlalchemy import Column, Integer, String, Date, DateTime, Boolean, JSON, Float, ForeignKey, Text
from sqlalchemy.orm import relationship
from app.database import Base
from datetime import datetime

class Employee(Base):
   """Таблица сотрудников"""
   __tablename__ = "employees"

   id = Column(Integer, primary_key=True, index=True)
   name = Column(String(255), nullable=False)
   employee_number = Column(String(50), unique=True, nullable=False, index=True)
   position = Column(String(255), nullable=True)
   department = Column(String(255), nullable=True)
   email = Column(String(255), unique=True, nullable=True)
   phone = Column(String(50), nullable=True)
   face_encodings = Column(JSON, nullable=True)
   body_encodings = Column(JSON, nullable=True)
   workspace_id = Column(Integer, ForeignKey("workspaces.id"), nullable=True)
   photo_url = Column(String(500), nullable=True)
   is_active = Column(Boolean, default=True)
   created_at = Column(DateTime, default=datetime.utcnow)
   updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
   workspace = relationship("Workspace", back_populates="employees")
   presence_logs = relationship("PresenceLog", back_populates="employee")

   def __repr__(self):
       return f"<Employee(id={self.id}, number='{self.employee_number}', name='{self.name}')>"

class Workspace(Base):
   """Рабочие зоны на видеопотоке"""
   __tablename__ = "workspaces"

   id = Column(Integer, primary_key=True, index=True)
   name = Column(String(255), nullable=False)
   description = Column(Text, nullable=True)
   bbox_x = Column(Integer, nullable=False)
   bbox_y = Column(Integer, nullable=False)
   bbox_width = Column(Integer, nullable=False)
   bbox_height = Column(Integer, nullable=False)
   color = Column(String(7), default="#00FF00")
   is_active = Column(Boolean, default=True)
   created_at = Column(DateTime, default=datetime.utcnow)
   updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
   employees = relationship("Employee", back_populates="workspace")

   def __repr__(self):
       return f"<Workspace(id={self.id}, name='{self.name}')>"

class PresenceLog(Base):
   """Лог присутствия сотрудников"""
   __tablename__ = "presence_logs"


   id = Column(Integer, primary_key=True, index=True)
   employee_id = Column(Integer, ForeignKey("employees.id"), nullable=False, index=True)
   status = Column(String(20), nullable=False, index=True)
   timestamp = Column(DateTime, default=datetime.utcnow, index=True)
   position_x = Column(Integer, nullable=True)
   position_y = Column(Integer, nullable=True)
   confidence = Column(Float, nullable=True)
   recognition_method = Column(String(50), nullable=True)
   face_angle = Column(String(20), nullable=True)
   employee = relationship("Employee", back_populates="presence_logs")

   def __repr__(self):
       return f"<PresenceLog(employee_id={self.employee_id}, status={self.status})>"

class EmployeeDayRecord(Base):
   """Сводка за рабочий день"""
   __tablename__ = "employee_day_records"


   id = Column(Integer, primary_key=True, index=True)
   employee_id = Column(Integer, ForeignKey("employees.id"), nullable=False, index=True)
   work_date = Column(Date, nullable=False, index=True)
   current_status = Column(String(20), default="absent")
   last_seen = Column(DateTime, nullable=True)
   sessions = Column(JSON, default=list)
   total_present_minutes = Column(Integer, default=0)
   total_away_minutes = Column(Integer, default=0)
   first_arrival = Column(DateTime, nullable=True)
   last_departure = Column(DateTime, nullable=True)
   last_update = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
   created_at = Column(DateTime, default=datetime.utcnow)

   employee = relationship("Employee")


   def __repr__(self):
       return f"<DayRecord(employee_id={self.employee_id}, date={self.work_date}, status={self.current_status})>"

class SystemSettings(Base):
   """Настройки системы"""
   __tablename__ = "system_settings"


   id = Column(Integer, primary_key=True, index=True)
   key = Column(String(100), unique=True, nullable=False)
   value = Column(String(500), nullable=False)
   description = Column(Text, nullable=True)
   updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


   def __repr__(self):
       return f"<Setting(key='{self.key}', value='{self.value}')>"
