"""Bảng quy đổi thời gian tương đối -> ngày tuyệt đối, tính bằng code để LLM không phải tự cộng ngày."""
from __future__ import annotations

from datetime import datetime, timedelta

WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


def time_table(current_time: str) -> str:
    now = datetime.fromisoformat(current_time)
    d = now.date()
    day = lambda x: f"{x.isoformat()} ({WEEKDAYS[x.weekday()]})"
    lines = [f"Bây giờ: {now.isoformat()} — {WEEKDAYS[now.weekday()]}, {now:%H:%M}"]
    for name, k in [("hôm qua", -1), ("hôm nay", 0), ("ngày mai", 1), ("ngày kia / ngày mốt", 2)]:
        lines.append(f"- {name}: {day(d + timedelta(days=k))}")
    monday = d - timedelta(days=d.weekday())
    lines.append("- tuần này: " + "; ".join(f"{WEEKDAYS[i]} {(monday + timedelta(days=i)).isoformat()}" for i in range(7)))
    lines.append("- tuần sau: " + "; ".join(f"{WEEKDAYS[i]} {(monday + timedelta(days=7 + i)).isoformat()}" for i in range(7)))
    nm = (d.replace(day=1) + timedelta(days=32)).replace(day=1)
    lines.append(f"- tháng này: {d:%Y-%m}; tháng sau: {nm:%Y-%m}")
    lines.append("Buổi: sáng 06–11h, trưa 11–13h, chiều 13–18h, tối 18–22h. "
                 "Mốc giờ dạng YYYY-MM-DDTHH:MM:SS+07:00; ngày dạng YYYY-MM-DD.")
    return "\n".join(lines)
