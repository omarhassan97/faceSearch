import csv
import datetime
from pathlib import Path

ATTENDANCE_DIR = Path("database/attendance")


def log_attendance(name: str) -> None:
    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    filepath = ATTENDANCE_DIR / f"{today}.csv"
    write_header = not filepath.exists()
    with open(filepath, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["name", "timestamp"])
        writer.writerow([name, datetime.datetime.now().isoformat()])


def read_attendance(date_str: str) -> list[dict]:
    filepath = ATTENDANCE_DIR / f"{date_str}.csv"
    if not filepath.exists():
        return []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)
