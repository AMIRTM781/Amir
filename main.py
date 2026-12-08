"""
Highrise AI-only bot, adapted to the same runtime pattern as the supplied working bot:
- Flask keep-alive web endpoint
- Highrise BotDefinition + run_bot
- launched with: python main.py

Credentials are read from host environment variables, never hard-coded here.
"""

import asyncio
import logging
import os
import threading
import time
from collections import defaultdict, deque

from flask import Flask
from highrise import BaseBot, User
from highrise.__main__ import BotDefinition, main as run_bot
from openai import AsyncOpenAI

from config import (
    OWNER_USERNAME as CONFIG_OWNER_USERNAME,
    AI_MODEL_DEFAULT,
    MAX_REPLY_LENGTH,
    USER_COOLDOWN_SECONDS,
    MAX_HISTORY_MESSAGES,
)

# Preserve the old project's config convention for ROOM_ID and OWNER_USERNAME,
# while keeping the actual API token in host secrets/environment variables.
try:
    import tiba
    ROOM_ID = os.environ.get("ROOM_ID", getattr(tiba, "ROOM_ID", "")).strip()
    LEGACY_OWNER_USERNAME = getattr(tiba, "OWNER_USERNAME", "")
except ImportError:
    ROOM_ID = os.environ.get("ROOM_ID", "").strip()
    LEGACY_OWNER_USERNAME = ""

OWNER_USERNAME = os.environ.get(
    "OWNER_USERNAME",
    LEGACY_OWNER_USERNAME or CONFIG_OWNER_USERNAME,
).strip()

HIGHRISE_API_TOKEN = os.environ.get("HIGHRISE_API_TOKEN", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
AI_MODEL = os.environ.get("AI_MODEL", AI_MODEL_DEFAULT).strip()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("highrise-ai")

SYSTEM_PROMPT = """
You are a helpful, friendly AI assistant inside a public Highrise room.
Answer the user's actual question, not just with greetings.
Reply in the same language as the user (including Persian when they write Persian).
You can answer general knowledge, explanations, study questions, brainstorming,
and everyday questions. If you are unsure, say so instead of inventing facts.
Keep replies concise enough for a public game chat, usually 1-3 short sentences.
Be respectful. Do not request passwords, API keys, or private personal information.
"""


# ---------------------------------------------------------------------------
# Keep-alive web server — matches the supplied working bot's host pattern.
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def home():
    return "Highrise AI bot is running."


@app.route("/ping")
def ping():
    return "pong"


def start_keep_alive():
    port = int(os.environ.get("PORT", "5000"))
    thread = threading.Thread(
        target=lambda: app.run(
            host="0.0.0.0",
            port=port,
            debug=False,
            use_reloader=False,
        ),
        daemon=True,
    )
    thread.start()


class HiRiseAIBot(BaseBot):
    def __init__(self):
        super().__init__()
        self.ai = AsyncOpenAI(api_key=OPENAI_API_KEY)
        self.bot_user_id = None
        self.ai_enabled = True
        self.last_reply_at = defaultdict(float)
        self.history = defaultdict(
            lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
        )

    async def on_start(self, session_metadata):
        self.bot_user_id = getattr(session_metadata, "user_id", None)
        log.info("Highrise bot connected. Bot user ID: %s", self.bot_user_id)
        await self.highrise.chat("🤖 دستیار هوشمند فعاله! سؤالت رو بپرس.")

    def _is_owner(self, user: User) -> bool:
        return bool(
            OWNER_USERNAME
            and user.username
            and user.username.lower() == OWNER_USERNAME.lower()
        )

    async def on_chat(self, user: User, message: str):
        message = (message or "").strip()
        if not message:
            return

        # Do not respond to messages sent by this bot.
        if self.bot_user_id and user.id == self.bot_user_id:
            return

        # Owner controls. These commands are not sent to the AI.
        if self._is_owner(user):
            command = message.lower().strip()
            if command == "!ai off":
                self.ai_enabled = False
                await self.highrise.chat("هوش مصنوعی خاموش شد.")
                return
            if command == "!ai on":
                self.ai_enabled = True
                await self.highrise.chat("هوش مصنوعی روشن شد.")
                return
            if command == "!ai reset":
                self.history.clear()
                await self.highrise.chat("حافظه موقت گفتگو پاک شد.")
                return

        # Ignore bot-style commands, so the AI doesn't answer old bot commands.
        if message.startswith("!"):
            return

        if not self.ai_enabled:
            return

        # Prevent one user from flooding the room/API.
        now = time.monotonic()
        if now - self.last_reply_at[user.id] < USER_COOLDOWN_SECONDS:
            return
        self.last_reply_at[user.id] = now

        try:
            answer = await self._ask_ai(user.id, user.username, message)
            if answer:
                answer = answer.strip()
                if len(answer) > MAX_REPLY_LENGTH:
                    answer = answer[: MAX_REPLY_LENGTH - 3].rstrip() + "..."
                await self.highrise.chat(answer)
        except Exception:
            # Keep provider errors and secrets out of public room chat.
            log.exception("AI response failed for user %s", user.username)

    async def _ask_ai(self, user_id: str, username: str, message: str) -> str:
        conversation = list(self.history[user_id])
        conversation.append({
            "role": "user",
            "content": f"{username}: {message}",
        })

        result = await self.ai.responses.create(
            model=AI_MODEL,
            instructions=SYSTEM_PROMPT,
            input=conversation,
            max_output_tokens=180,
        )
        answer = (result.output_text or "").strip()

        if answer:
            self.history[user_id].append({
                "role": "user",
                "content": message,
            })
            self.history[user_id].append({
                "role": "assistant",
                "content": answer,
            })
        return answer


def run_bot_instance():
    missing = []
    if not ROOM_ID:
        missing.append("ROOM_ID")
    if not HIGHRISE_API_TOKEN:
        missing.append("HIGHRISE_API_TOKEN")
    if not OPENAI_API_KEY:
        missing.append("OPENAI_API_KEY")

    if missing:
        raise RuntimeError(
            "Missing host environment variable(s): " + ", ".join(missing)
        )

    log.info("Starting AI bot for room %s...", ROOM_ID[:8])
    bot = HiRiseAIBot()
    bot_definition = BotDefinition(bot, ROOM_ID, HIGHRISE_API_TOKEN)
    asyncio.run(run_bot([bot_definition]))


if __name__ == "__main__":
    start_keep_alive()
    run_bot_instance()
