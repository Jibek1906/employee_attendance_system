import os
from sqlalchemy import create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

load_dotenv()

DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "1234")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "tracking")
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

engine = create_engine(
   DATABASE_URL,
   pool_pre_ping=True,
   pool_size=10,
   max_overflow=20,
   echo=False
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
   """
   Dependency для FastAPI - предоставляет сессию БД
   Автоматически закрывает сессию после использования
   """
   db = SessionLocal()
   try:
       yield db
   finally:
       db.close()

def init_db():
   """
   Инициализация базы данных
   Создаёт все таблицы, если их ещё нет
   """
   from app.models import Employee, EmployeeDayRecord, Workspace, PresenceLog, SystemSettings
 
   print("🔧 Создание таблиц в базе данных...")
   Base.metadata.create_all(bind=engine)
   print("✅ Таблицы успешно созданы!")
 
   db = SessionLocal()
   try:
       from app.models import SystemSettings
     
       default_settings = [
           {"key": "motion_threshold", "value": "25", "description": "Порог чувствительности движения"},
           {"key": "motion_min_area", "value": "500", "description": "Минимальная область движения в пикселях"},
           {"key": "motion_cooldown", "value": "5", "description": "Cooldown после движения (секунд)"},
           {"key": "absence_threshold", "value": "10", "description": "Секунд отсутствия для фиксации ухода"},
           {"key": "detection_threshold", "value": "0.42", "description": "Порог детекции лиц"},
           {"key": "similarity_threshold", "value": "0.28", "description": "Порог распознавания лиц"},
           {"key": "reid_threshold", "value": "0.7", "description": "Порог распознавания по телу"},
           {"key": "enable_reid", "value": "true", "description": "Включить распознавание по телу"},
           {"key": "employee_number_prefix", "value": "EMP", "description": "Префикс табельного номера"},
           {"key": "employee_number_digits", "value": "3", "description": "Количество цифр в номере"},
       ]
     
       for setting in default_settings:
           existing = db.query(SystemSettings).filter(SystemSettings.key == setting["key"]).first()
           if not existing:
               db.add(SystemSettings(**setting))
     
       db.commit()
       print("✅ Настройки системы инициализированы!")
     
       from app.models import Workspace
       workspace_count = db.query(Workspace).count()

   except Exception as e:
       print(f"⚠️ Ошибка при инициализации настроек: {e}")
       db.rollback()
   finally:
       db.close()

def check_connection():
   """Проверка подключения к БД"""
   try:
       db = SessionLocal()
       db.execute(text("SELECT 1"))
       db.close()
       print("✅ Подключение к базе данных успешно!")
       return True
   except Exception as e:
       print(f"❌ Ошибка подключения к БД: {e}")
       return False