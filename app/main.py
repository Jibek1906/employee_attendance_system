from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from datetime import datetime, timezone
import pytz
from app.utils import get_bishkek_time
from typing import List, Optional
import numpy as np
import io
from PIL import Image
import os
import cv2
import time
import json
import logging
from sqlalchemy import text
from app.database import get_db, init_db, check_connection
from app import crud, schemas
from app.models import Employee
from app.camera_processor import PresenceCameraProcessor, create_imou_processor
import os
import platform


os.environ['TZ'] = 'Asia/Bishkek'
if platform.system() != 'Windows':
    import time
    time.tzset()

camera_processor_instance = None

def get_camera_processor():
   global camera_processor_instance
   if camera_processor_instance is None:
       camera_source = os.getenv("CAMERA_SOURCE", "local")
       if camera_source == "imou":
           camera_processor_instance = create_imou_processor()
       else:
           camera_processor_instance = PresenceCameraProcessor(
               camera_source=os.getenv("LOCAL_CAMERA_ID", "0"),
               absence_threshold=int(os.getenv("ABSENCE_THRESHOLD", 10))
           )
       if camera_processor_instance is not None:
           camera_processor_instance.connect_camera()
   return camera_processor_instance

app = FastAPI(
   title="Employee Presence System",
   description="Система учёта присутствия на рабочих местах",
   version="4.0.0"
)

app.add_middleware(
   CORSMiddleware,
   allow_origins=["*"],
   allow_credentials=True,
   allow_methods=["*"],
   allow_headers=["*"],
)

if os.path.exists("static"):
   app.mount("/static", StaticFiles(directory="static"), name="static")

logger = logging.getLogger(__name__)

@app.post("/api/embedding")
async def upload_employee_photo(
   file: UploadFile = File(...),
   employee_id: int = Form(...),
   angle: Optional[str] = Form("front"),
   quality_threshold: float = Form(0.3)
):
   """Добавить фото сотрудника (лицо + тело)"""
   try:
       import insightface
       from insightface.app import FaceAnalysis
     
       image_bytes = await file.read()
       img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
       img_np = np.array(img)
     
       db = next(get_db())
       employee = crud.get_employee(db, employee_id)
     
       if not employee:
           logger.error(f"❌ Сотрудник не найден для employee_id={employee_id} при загрузке фото")
           return {"success": False, "error": f"Сотрудник не найден (employee_id={employee_id})"}
     
       if not hasattr(upload_employee_photo, "face_model"):
           upload_employee_photo.face_model = FaceAnalysis(name='buffalo_sc')
           upload_employee_photo.face_model.prepare(ctx_id=-1, det_size=(640, 640))
     
       model = upload_employee_photo.face_model
       faces = model.get(img_np)
     
       embeddings_added = []
     
       if faces and len(faces) > 0:
           best_face = max(faces, key=lambda f: f.det_score)
         
           face_embedding = best_face.embedding.astype(float).tolist()
           quality = float(best_face.det_score)
         
           face_obj = {
               "embedding": face_embedding,
               "angle": angle,
               "quality": quality,
           "timestamp": pytz.utc.localize(datetime.utcnow()).astimezone(pytz.timezone("Asia/Bishkek")).isoformat()
           }
         
           if employee.face_encodings:
               try:
                   existing = json.loads(employee.face_encodings)
                   if not isinstance(existing, list):
                       existing = []
                   existing.append(face_obj)
               except:
                   existing = [face_obj]
           else:
               existing = [face_obj]
         
           employee.face_encodings = json.dumps(existing)
           embeddings_added.append(f"face_{angle}")
         
           bbox = best_face.bbox.astype(int)
       else:
           h, w = img_np.shape[:2]
           bbox = [0, 0, w, h]
     
       from app.main import get_camera_processor
       processor = get_camera_processor()
       h, w = img_np.shape[:2]
       body_bbox = (
           max(0, bbox[0] - 50),
           max(0, bbox[1] - 100),
           min(w, bbox[2] + 50),
           min(h, bbox[3] + 200)
       )
       body_features = None
       if processor:
           body_features = processor.get_osnet_body_embedding(img_np, body_bbox)
       if body_features is not None and len(body_features) > 0:
           body_obj = {
               "embedding": body_features.tolist(),
               "quality": 0.8,
               "angle": angle,
               "timestamp": pytz.utc.localize(datetime.utcnow()).astimezone(pytz.timezone("Asia/Bishkek")).isoformat()
           }
           if employee.body_encodings:
               try:
                   existing_body = json.loads(employee.body_encodings)
                   if not isinstance(existing_body, list):
                       existing_body = []
                   existing_body.append(body_obj)
               except:
                   existing_body = [body_obj]
           else:
               existing_body = [body_obj]
           employee.body_encodings = json.dumps(existing_body)
           embeddings_added.append("body")


       db.commit()
     
       logger.info(f"✅ Добавлено фото для {employee.name}: {', '.join(embeddings_added)}")
     
       processor = get_camera_processor()
       if processor:
           processor.reload_data_from_db()
     
       return {
           "success": True,
           "message": f"Добавлено: {', '.join(embeddings_added)}",
           "embeddings_added": embeddings_added,
           "has_face": len([e for e in embeddings_added if 'face' in e]) > 0,
           "has_body": "body" in embeddings_added
       }
 
   except Exception as e:
       logger.error(f"❌ Ошибка загрузки фото: {e}")
       import traceback
       traceback.print_exc()
       return {"success": False, "error": f"Ошибка сервера: {str(e)}"}

@app.post("/api/workspaces", response_model=schemas.Workspace)
async def create_workspace(workspace: schemas.WorkspaceCreate, db: Session = Depends(get_db)):
   """Создать рабочую зону"""
   new_workspace = crud.create_workspace(db, workspace)
 
   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()
 
   return new_workspace

@app.get("/api/workspaces", response_model=List[schemas.Workspace])
async def get_workspaces(db: Session = Depends(get_db)):
   """Получить список зон"""
   return crud.get_workspaces(db)

@app.get("/api/workspaces/{workspace_id}", response_model=schemas.Workspace)
async def get_workspace(workspace_id: int, db: Session = Depends(get_db)):
   """Получить зону по ID"""
   workspace = crud.get_workspace(db, workspace_id)
   if not workspace:
       raise HTTPException(status_code=404, detail="Зона не найдена")
   return workspace

@app.put("/api/workspaces/{workspace_id}")
async def update_workspace(workspace_id: int, workspace_data: dict, db: Session = Depends(get_db)):
   """Обновить зону"""
   updated = crud.update_workspace(db, workspace_id, workspace_data)
   if not updated:
       raise HTTPException(status_code=404, detail="Зона не найдена")
 
   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()
 
   return updated

@app.delete("/api/workspaces/{workspace_id}")
async def delete_workspace(workspace_id: int, db: Session = Depends(get_db)):
   """Удалить зону"""
   if not crud.delete_workspace(db, workspace_id):
       raise HTTPException(status_code=404, detail="Зона не найдена")
   return {"success": True}

@app.post("/api/employees", response_model=schemas.Employee)
async def create_employee(employee: schemas.EmployeeCreate, db: Session = Depends(get_db)):
   """Создать сотрудника"""
   try:
       new_employee = crud.create_employee(db, employee)
   except Exception as e:
       import psycopg2
       from sqlalchemy.exc import IntegrityError
       if isinstance(e, IntegrityError) or (hasattr(e, 'orig') and isinstance(e.orig, psycopg2.errors.UniqueViolation)):
           db.rollback()
           return {"detail": "Email уже используется другим сотрудником", "success": False}
       raise


   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()


   logger.info(f"✅ Создан сотрудник: {new_employee.name} (№{new_employee.employee_number})")


   return new_employee

@app.get("/api/employees/{employee_id}", response_model=schemas.Employee)
async def get_employee(employee_id: int, db: Session = Depends(get_db)):
   """Получить сотрудника по ID"""
   employee = crud.get_employee(db, employee_id)
   if not employee:
       raise HTTPException(status_code=404, detail="Сотрудник не найден")
   return employee

@app.get("/api/employees", response_model=List[schemas.Employee])
async def get_employees(
   skip: int = 0,
   limit: int = 100,
   active_only: bool = True,
   db: Session = Depends(get_db)
):
   """Получить список сотрудников"""
   return crud.get_employees(db, skip, limit, active_only)

@app.get("/api/employees/next-number")
async def get_next_employee_number():
   """Получить следующий табельный номер"""
   try:
       db = next(get_db())
    
       db.execute(text("SELECT 1"))
     
       next_number = crud.generate_employee_number(db)
       return {"next_number": next_number}
   except Exception as e:
       logger.error(f"Ошибка получения номера сотрудника: {e}")
       return {"next_number": "EMP001", "error": "Используется временный номер"}

@app.get("/api/camera/snapshot")
async def get_camera_snapshot():
   """Получить снимок с камеры"""
   processor = get_camera_processor()
 
   if processor is None:
       raise HTTPException(status_code=500, detail="Камера не доступна")
 
   frame = processor.get_snapshot()
 
   if frame is None:
       raise HTTPException(status_code=500, detail="Не удалось получить кадр")
 
   ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
 
   if not ret:
       raise HTTPException(status_code=500, detail="Ошибка кодирования")
 
   return Response(content=jpeg.tobytes(), media_type="image/jpeg")

@app.get("/api/status/current")
async def get_current_status(db: Session = Depends(get_db)):
   """Получить текущий статус всех сотрудников"""
   return crud.get_current_status(db)

@app.get("/api/presence-logs")
async def get_presence_logs(
   employee_id: Optional[int] = None,
   start_date: Optional[str] = None,
   end_date: Optional[str] = None,
   db: Session = Depends(get_db)
):
   """Получить логи присутствия"""
   start_dt = datetime.fromisoformat(start_date) if start_date else None
   end_dt = datetime.fromisoformat(end_date) if end_date else None
 
   logs = crud.get_presence_logs(db, employee_id, start_dt, end_dt)
 
   return [{
       "id": log.id,
       "employee_id": log.employee_id,
       "status": log.status,
       "timestamp": (pytz.utc.localize(log.timestamp).astimezone(pytz.timezone("Asia/Bishkek")).isoformat() if log.timestamp else None),
       "position": {"x": log.position_x, "y": log.position_y} if log.position_x else None,
       "confidence": log.confidence,
       "method": log.recognition_method,
       "face_angle": log.face_angle
   } for log in logs]

def mjpeg_stream():
   """MJPEG стрим с зонами"""
   processor = get_camera_processor()
 
   if processor is None:
       while True:
           yield (b"--frame\r\n"
                  b"Content-Type: image/jpeg\r\n\r\n" + b"" + b"\r\n")
           time.sleep(0.1)
 
   while True:
       frame = processor.get_latest_frame()
     
       if frame is None:
           time.sleep(0.05)
           continue
     
       ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
     
       if not ret:
           continue
     
       yield (b"--frame\r\n"
              b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
     
       time.sleep(0.03)

@app.get("/video_feed")
def video_feed():
   """Видеопоток с зонами"""
   return StreamingResponse(
       mjpeg_stream(),
       media_type="multipart/x-mixed-replace; boundary=frame"
   )

@app.post("/api/reload-data")
async def reload_data():
   """Перезагрузить все данные из БД"""
   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()
       return {"success": True, "message": "Данные перезагружены"}
   return {"success": False, "error": "Процессор не доступен"}

@app.on_event("startup")
async def startup_event():
   print("🚀 Запуск системы учёта присутствия...")
 
   if not check_connection():
       print("❌ Нет подключения к БД!")
       return
 
   init_db()
   print("✅ База данных готова")
 
   processor = get_camera_processor()
   if processor:
       processor.start()
       print("✅ Процессор камеры запущен")

@app.get("/", response_class=HTMLResponse)
async def root():
   """Главная страница"""
   dashboard_path = "static/dashboard.html"
   if os.path.exists(dashboard_path):
       return FileResponse(dashboard_path)
   return HTMLResponse("<h1>Система учёта присутствия</h1>")

@app.get("/health")
async def health_check():
   """Проверка здоровья системы"""
   return {
       "status": "healthy",
       "timestamp": pytz.utc.localize(datetime.utcnow()).astimezone(pytz.timezone("Asia/Bishkek")).isoformat(),
       "database": "connected" if check_connection() else "disconnected"
   }

@app.put("/api/employees/{employee_id}")
async def update_employee(
   employee_id: int,
   employee_data: dict,
   db: Session = Depends(get_db)
):
   """Обновить данные сотрудника"""
   updated = crud.update_employee(db, employee_id, employee_data)
   if not updated:
       raise HTTPException(status_code=404, detail="Сотрудник не найден")
 
   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()
 
   logger.info(f"✅ Обновлен сотрудник: {updated.name}")
   return updated

@app.delete("/api/employees/{employee_id}")
async def delete_employee(employee_id: int, db: Session = Depends(get_db)):
   """Удалить сотрудника (мягкое удаление)"""
   if not crud.delete_employee(db, employee_id):
       raise HTTPException(status_code=404, detail="Сотрудник не найден")
 
   processor = get_camera_processor()
   if processor:
       processor.reload_data_from_db()
 
   return {"success": True, "message": "Сотрудник удален"}

@app.get("/api/employees/{employee_id}/photos")
async def get_employee_photos(employee_id: int, db: Session = Depends(get_db)):
   """Получить информацию о фото сотрудника"""
   employee = crud.get_employee(db, employee_id)
   if not employee:
       raise HTTPException(status_code=404, detail="Сотрудник не найден")
 
   face_count = 0
   body_count = 0
 
   if employee.face_encodings:
       try:
           face_data = json.loads(employee.face_encodings)
           if isinstance(face_data, list):
               face_count = len(face_data)
       except:
           pass
 
   if employee.body_encodings:
       try:
           body_data = json.loads(employee.body_encodings)
           if isinstance(body_data, list):
               body_count = len(body_data)
       except:
           pass
 
   return {
       "employee_id": employee_id,
       "face_photos_count": face_count,
       "body_photos_count": body_count,
       "has_photos": face_count > 0 or body_count > 0
   }

@app.put("/api/presence-logs/{log_id}")
async def update_presence_log(
    log_id: int,
    log_data: dict,
    db: Session = Depends(get_db)
):
    """Обновить лог присутствия"""
    try:
        log = db.query(PresenceLog).filter(PresenceLog.id == log_id).first()
        
        if not log:
            raise HTTPException(status_code=404, detail="Лог не найден")
        
        if "status" in log_data:
            log.status = log_data["status"]
        
        if "timestamp" in log_data:
            from datetime import datetime
            log.timestamp = datetime.fromisoformat(log_data["timestamp"].replace('Z', '+00:00'))
        
        if "position_x" in log_data:
            log.position_x = log_data["position_x"]
        
        if "position_y" in log_data:
            log.position_y = log_data["position_y"]
        
        if "confidence" in log_data:
            log.confidence = log_data["confidence"]
        
        if "recognition_method" in log_data:
            log.recognition_method = log_data["recognition_method"]
        
        db.commit()
        db.refresh(log)
        
        work_date = log.timestamp.date()
        crud.update_day_record_on_status_change(
            db, log.employee_id, log.status, log.timestamp
        )
        
        logger.info(f"✅ Обновлен лог {log_id}: {log.status} в {log.timestamp}")
        
        return {
            "success": True,
            "message": "Лог обновлен",
            "log": {
                "id": log.id,
                "employee_id": log.employee_id,
                "status": log.status,
                "timestamp": log.timestamp.isoformat()
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Ошибка обновления лога: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ошибка сервера: {str(e)}")


@app.delete("/api/presence-logs/{log_id}")
async def delete_presence_log(log_id: int, db: Session = Depends(get_db)):
    """Удалить лог присутствия"""
    try:
        log = db.query(PresenceLog).filter(PresenceLog.id == log_id).first()
        
        if not log:
            raise HTTPException(status_code=404, detail="Лог не найден")
        
        employee_id = log.employee_id
        timestamp = log.timestamp
        
        db.delete(log)
        db.commit()
        
        logger.info(f"✅ Удален лог {log_id}")
        
        return {
            "success": True,
            "message": "Лог удален"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Ошибка удаления лога: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка сервера: {str(e)}")


@app.get("/api/employees/{employee_id}/history")
async def get_employee_monthly_history(
    employee_id: int,
    year: int,
    month: int,
    db: Session = Depends(get_db)
):
    """Получить историю сотрудника за месяц (оптимизированный запрос)"""
    try:
        from datetime import date
        import calendar
        
        first_day = date(year, month, 1)
        last_day = date(year, month, calendar.monthrange(year, month)[1])
        
        logs = db.query(PresenceLog).filter(
            PresenceLog.employee_id == employee_id,
            PresenceLog.timestamp >= first_day,
            PresenceLog.timestamp <= last_day
        ).order_by(PresenceLog.timestamp.desc()).all()
        
        days_data = {}
        for log in logs:
            day_key = log.timestamp.strftime('%Y-%m-%d')
            if day_key not in days_data:
                days_data[day_key] = []
            
            days_data[day_key].append({
                "id": log.id,
                "status": log.status,
                "timestamp": log.timestamp.isoformat(),
                "confidence": log.confidence,
                "method": log.recognition_method
            })
        
        return {
            "employee_id": employee_id,
            "year": year,
            "month": month,
            "days": days_data
        }
    
    except Exception as e:
        logger.error(f"❌ Ошибка получения истории: {e}")
        raise HTTPException(status_code=500, detail=f"Ошибка сервера: {str(e)}")

from app.models import PresenceLog