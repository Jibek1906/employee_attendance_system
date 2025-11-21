from datetime import datetime
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except ImportError:
    from pytz import timezone as ZoneInfo

def get_bishkek_time():
    """Return current time in Asia/Bishkek timezone (UTC+6)."""
    try:
        # Python 3.9+ zoneinfo
        return datetime.now(ZoneInfo("Asia/Bishkek"))
    except Exception:
        # Fallback for pytz
        import pytz
        return datetime.now(pytz.timezone("Asia/Bishkek"))
