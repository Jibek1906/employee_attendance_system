import os
from dotenv import load_dotenv

load_dotenv()

IMOU_APP_ID = os.getenv("IMOU_APP_ID", "")
IMOU_APP_SECRET = os.getenv("IMOU_APP_SECRET", "")
IMOU_DEVICE_ID = os.getenv("IMOU_DEVICE_ID", "")
IMOU_CHANNEL_ID = os.getenv("IMOU_CHANNEL_ID", "0")
IMOU_REGION = os.getenv("IMOU_REGION", "sg")
