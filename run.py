"""
Скрипт запуска системы учёта рабочего времени v4.0
С рабочими зонами и отслеживанием присутствия
"""


import os
import sys
import time
import signal
import logging
from multiprocessing import Process
from dotenv import load_dotenv

logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()


def run_api_server():
   """Запуск FastAPI сервера"""
   import uvicorn
   from app.main import app
  
   api_host = os.getenv("API_HOST", "127.0.0.1")
   api_port = int(os.getenv("API_PORT", 9000))
  
   logger.info(f"🚀 Запуск API сервера на http://{api_host}:{api_port}")
  
   uvicorn.run(
       app,
       host=api_host,
       port=api_port,
       log_level="info",
       access_log=True
   )


def run_camera_processor():
   """Запуск обработчика камеры с отслеживанием присутствия"""
   from app.camera_processor import PresenceCameraProcessor, create_imou_processor
   from app.database import check_connection
  
   time.sleep(3)
  
   logger.info("📹 Запуск обработчика камеры с отслеживанием присутствия...")
  
   if not check_connection():
       logger.error("❌ Нет подключения к базе данных! Камера не запущена.")
       return
  
   camera_source = os.getenv("CAMERA_SOURCE", "local")
  
   if camera_source == "imou":
       logger.info("📷 Используется Imou камера")
       processor = create_imou_processor()
      
       if not processor:
           logger.error("❌ Не удалось создать Imou процессор")
           return
   else:
       logger.info("📷 Используется локальная камера с отслеживанием присутствия")
       local_camera_id = os.getenv("LOCAL_CAMERA_ID", "0")
      
       processor = PresenceCameraProcessor(
           camera_source=local_camera_id,
           absence_threshold=int(os.getenv("ABSENCE_THRESHOLD", 10))
       )
  
   try:
       processor.run()
   except KeyboardInterrupt:
       logger.info("⏹️ Остановка камеры по запросу пользователя")
       processor.stop()
   except Exception as e:
       logger.error(f"❌ Ошибка в обработчике камеры: {e}")
       import traceback
       traceback.print_exc()


def check_database():
   """Проверка и инициализация базы данных"""
   from app.database import check_connection, init_db
  
   logger.info("🔧 Проверка базы данных...")
  
   if not check_connection():
       logger.error("❌ Не удалось подключиться к PostgreSQL!")
       logger.error(f"📋 Проверьте настройки в .env:")
       logger.error(f"   DB_HOST={os.getenv('DB_HOST')}")
       logger.error(f"   DB_PORT={os.getenv('DB_PORT')}")
       logger.error(f"   DB_NAME={os.getenv('DB_NAME')}")
       logger.error(f"   DB_USER={os.getenv('DB_USER')}")
       return False
  
   logger.info("✅ Подключение к БД успешно")
  
   try:
       init_db()
       logger.info("✅ База данных инициализирована")
       return True
   except Exception as e:
       logger.error(f"❌ Ошибка инициализации БД: {e}")
       return False


def print_startup_info():
   """Вывод информации о запуске"""
   api_host = os.getenv("API_HOST", "127.0.0.1")
   api_port = os.getenv("API_PORT", 9000)
  
   print("\n" + "="*70)
   print("🎉  СИСТЕМА УЧЁТА ПРИСУТСТВИЯ v4.0 ЗАПУЩЕНА")
   print("="*70)
   print(f"\n📊 Дашборд:          http://{api_host}:{api_port}/")
   print(f"📖 API документация: http://{api_host}:{api_port}/docs")
   print(f"📹 Видеопоток:       http://{api_host}:{api_port}/video_feed")
  
   print("\n🎯 Возможности v4.0:")
   print("   ✓ Автогенерация табельных номеров (EMP001, EMP002, ...)")
   print("   ✓ Мульти-ракурсное распознавание лиц (анфас, профиль)")
   print("   ✓ Распознавание по силуэту/телу (если лицо не видно)")
   print("   ✓ Рабочие зоны - отслеживание присутствия на рабочем месте")
   print("   ✓ Три статуса: present (в зоне), away (в кадре), absent (не в кадре)")
   print("   ✓ Автоматическое определение ухода по таймауту")
  
   print("\n⚙️  Текущие настройки:")
   print(f"   • Порог отсутствия: {os.getenv('ABSENCE_THRESHOLD', 10)} сек")
   print(f"   • Порог распознавания лиц: {os.getenv('SIMILARITY_THRESHOLD', 0.28)}")
   print(f"   • Распознавание по телу: {os.getenv('ENABLE_REID', 'true')}")
   print(f"   • Префикс табельного номера: {os.getenv('EMPLOYEE_NUMBER_PREFIX', 'EMP')}")
  
   print(f"\n🔧 Конфигурация: {os.path.abspath('.env')}")
   print("\n💡 Для остановки нажмите Ctrl+C")
   print("="*70 + "\n")


def main():
   """Главная функция запуска"""
   logger.info("🚀 Запуск системы учёта присутствия v4.0...")
  
   if not os.path.exists(".env"):
       logger.warning("⚠️  Файл .env не найден! Используются значения по умолчанию")
       logger.warning("⚠️  Рекомендуется создать .env файл с вашими настройками")
  
   if not check_database():
       logger.error("❌ Не удалось инициализировать базу данных!")
       logger.error("💡 Убедитесь что PostgreSQL запущен и доступен")
       sys.exit(1)
  
   api_process = Process(target=run_api_server)
   api_process.start()
  
   time.sleep(2)
  
   camera_process = Process(target=run_camera_processor)
   camera_process.start()
  
   print_startup_info()
  
   def signal_handler(sig, frame):
       logger.info("\n⏹️  Остановка системы...")
       api_process.terminate()
       camera_process.terminate()
      
       logger.info("⏳ Ожидание завершения процессов...")
       api_process.join(timeout=5)
       camera_process.join(timeout=5)
      
       if api_process.is_alive():
           logger.warning("⚠️  Принудительная остановка API")
           api_process.kill()
      
       if camera_process.is_alive():
           logger.warning("⚠️  Принудительная остановка камеры")
           camera_process.kill()
      
       logger.info("✅ Система остановлена")
       sys.exit(0)
  
   signal.signal(signal.SIGINT, signal_handler)
   signal.signal(signal.SIGTERM, signal_handler)
  
   try:
       while True:
           if not api_process.is_alive():
               logger.error("❌ API сервер остановился!")
               break
          
           if not camera_process.is_alive():
               logger.error("❌ Обработчик камеры остановился!")
               break
          
           time.sleep(5)
      
       logger.error("❌ Система остановлена из-за ошибки процесса")
       signal_handler(None, None)
      
   except KeyboardInterrupt:
       signal_handler(None, None)


if __name__ == "__main__":
   if sys.version_info < (3, 8):
       print("❌ Требуется Python 3.8 или выше!")
       sys.exit(1)
  
   main()


