"""消息和对话模型"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List


@dataclass
class Message:
    """单条消息"""
    sender: str  # "对方" / "本人"
    time: datetime
    content: str
    message_type: str = "text"  # "text" / "image" / "voice" / "emoji"
    reply_delay_seconds: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "time": self.time.isoformat(),
            "content": self.content,
            "message_type": self.message_type,
            "reply_delay_seconds": self.reply_delay_seconds,
        }


@dataclass
class Conversation:
    """完整对话记录"""
    contact_name: str
    screenshot_time: str
    messages: List[Message] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "contact_name": self.contact_name,
            "screenshot_time": self.screenshot_time,
            "messages": [msg.to_dict() for msg in self.messages],
            "metadata": self.metadata,
        }
