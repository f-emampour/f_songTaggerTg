"""Must-join channel membership verification service with Redis caching and event-driven updates."""

import asyncio
from datetime import datetime
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from aiogram import Bot
from aiogram.enums import ChatMemberStatus
from aiogram.types import Chat, ChatMemberUpdated, User

from app.database.models import RequiredChannel
from app.database.repository import DatabaseRepository
from app.services.message_service import MessageService

logger = logging.getLogger(__name__)

ALLOWED_STATUSES = {
    ChatMemberStatus.MEMBER,
    ChatMemberStatus.ADMINISTRATOR,
    ChatMemberStatus.CREATOR,
    "member",
    "administrator",
    "creator",
}

DISALLOWED_STATUSES = {
    ChatMemberStatus.LEFT,
    ChatMemberStatus.KICKED,
    ChatMemberStatus.RESTRICTED,
    "left",
    "kicked",
    "restricted",
}


class MustJoinService:
    """
    Verifies that users have joined mandatory broadcast channels.
    Supports Redis caching, event-driven updates from ChatMemberUpdated,
    out-of-order protection, write-amplification protection, and real-time auto-unblock.
    """

    def __init__(
        self,
        repository: DatabaseRepository,
        redis_client: Optional[Any] = None,
        bot_prefix: str = "songtaggerlee",
        member_ttl: int = 86400,
        not_member_ttl: int = 30,
    ):
        self.repository = repository
        self.redis = redis_client
        self.bot_prefix = bot_prefix.rstrip(":")
        self.member_ttl = member_ttl
        self.not_member_ttl = not_member_ttl

        # In-memory fallback structures when Redis is absent (e.g. testing)
        self._mem_cache: Dict[str, Tuple[str, float]] = {}  # key -> (status, expire_at)
        self._mem_known_users: Set[int] = set()
        self._mem_timestamps: Dict[str, int] = {}  # key -> last_event_ts
        self._mem_prompts: Dict[int, Tuple[int, int, float]] = {}  # user_id -> (chat_id, msg_id, expire_at)

    def _clean_channel_key(self, channel: RequiredChannel) -> str:
        """Returns normalized identifier for channel in Redis keys."""
        if channel.username:
            return channel.username.lower().lstrip("@")
        clean_id = str(channel.channel_id).replace("-100", "").lstrip("@")
        return clean_id

    def _clean_chat_key(self, chat: Chat) -> str:
        """Returns normalized identifier for Chat object."""
        if chat.username:
            return chat.username.lower().lstrip("@")
        return str(chat.id).replace("-100", "").lstrip("@")

    def _matches_channel(self, channel: RequiredChannel, chat: Chat) -> bool:
        """Determines if a Telegram Chat matches a RequiredChannel configuration."""
        ch_id_str = str(channel.channel_id).strip()
        chat_id_str = str(chat.id).strip()
        if ch_id_str == chat_id_str:
            return True
        if ch_id_str.replace("-100", "") == chat_id_str.replace("-100", ""):
            return True
        if chat.username:
            chat_user = chat.username.lower().lstrip("@")
            if channel.username and channel.username.lower().lstrip("@") == chat_user:
                return True
            if ch_id_str.lower().lstrip("@") == chat_user:
                return True
        return False

    # --- Write-Amplification Protection: Known Users ---

    async def record_known_user(self, user_id: int) -> None:
        """Records user in {bot_prefix}:known_users set."""
        if self.redis:
            try:
                await self.redis.sadd(f"{self.bot_prefix}:known_users", str(user_id))
            except Exception as e:
                logger.warning(f"Redis sadd known_users error: {e}")
        else:
            self._mem_known_users.add(user_id)

    async def is_known_user(self, user_id: int) -> bool:
        """Checks if user exists in {bot_prefix}:known_users set."""
        if self.redis:
            try:
                return bool(await self.redis.sismember(f"{self.bot_prefix}:known_users", str(user_id)))
            except Exception as e:
                logger.warning(f"Redis sismember known_users error: {e}")
                return True  # Fail-open to avoid losing updates on Redis glitch
        return user_id in self._mem_known_users

    # --- Prompt Message Tracking & Cleanup ---

    async def save_must_join_prompt(self, user_id: int, chat_id: int, message_id: int) -> None:
        """Saves prompt message {chat_id}:{message_id} in {bot_prefix}:must_join_msg:{user_id}."""
        key = f"{self.bot_prefix}:must_join_msg:{user_id}"
        val = f"{chat_id}:{message_id}"
        if self.redis:
            try:
                await self.redis.set(key, val, ex=86400)
            except Exception as e:
                logger.warning(f"Redis set must_join_msg error: {e}")
        else:
            self._mem_prompts[user_id] = (chat_id, message_id, time.time() + 86400)

    async def get_and_clear_must_join_prompt(self, user_id: int) -> Optional[Tuple[int, int]]:
        """Retrieves and deletes the pending must-join prompt message for user."""
        key = f"{self.bot_prefix}:must_join_msg:{user_id}"
        val = None
        if self.redis:
            try:
                val = await self.redis.get(key)
                if val:
                    await self.redis.delete(key)
            except Exception as e:
                logger.warning(f"Redis get/del must_join_msg error: {e}")
        else:
            entry = self._mem_prompts.pop(user_id, None)
            if entry and entry[2] > time.time():
                return entry[0], entry[1]

        if val:
            try:
                chat_s, msg_s = str(val).split(":")
                return int(chat_s), int(msg_s)
            except Exception:
                pass
        return None

    # --- Cache Access Helpers ---

    async def _get_cached_status(self, channel_key: str, user_id: int) -> Optional[str]:
        """Reads cached member status from Redis or memory."""
        key = f"{self.bot_prefix}:must_join:{channel_key}:{user_id}"
        if self.redis:
            try:
                val = await self.redis.get(key)
                return str(val) if val else None
            except Exception as e:
                logger.warning(f"Redis get status error: {e}")
                return None
        else:
            entry = self._mem_cache.get(key)
            if entry:
                status, expire_at = entry
                if expire_at > time.time():
                    return status
                self._mem_cache.pop(key, None)
            return None

    async def _set_cached_status(self, channel_key: str, user_id: int, status: str, ttl: int) -> None:
        """Writes member status to Redis or memory with TTL."""
        key = f"{self.bot_prefix}:must_join:{channel_key}:{user_id}"
        if self.redis:
            try:
                await self.redis.set(key, status, ex=ttl)
            except Exception as e:
                logger.warning(f"Redis set status error: {e}")
        else:
            self._mem_cache[key] = (status, time.time() + ttl)

    async def _get_last_timestamp(self, channel_key: str, user_id: int) -> Optional[int]:
        """Reads last event timestamp for out-of-order check."""
        key = f"{self.bot_prefix}:must_join_ts:{channel_key}:{user_id}"
        if self.redis:
            try:
                val = await self.redis.get(key)
                return int(val) if val is not None else None
            except Exception as e:
                logger.warning(f"Redis get ts error: {e}")
                return None
        else:
            return self._mem_timestamps.get(key)

    async def _set_last_timestamp(self, channel_key: str, user_id: int, ts: int) -> None:
        """Saves last event timestamp with 24h TTL."""
        key = f"{self.bot_prefix}:must_join_ts:{channel_key}:{user_id}"
        if self.redis:
            try:
                await self.redis.set(key, str(ts), ex=86400)
            except Exception as e:
                logger.warning(f"Redis set ts error: {e}")
        else:
            self._mem_timestamps[key] = ts

    # --- Membership Verification ---

    async def check_user_membership(
        self, bot: Bot, user_id: int
    ) -> Tuple[bool, List[RequiredChannel]]:
        """
        Check whether user_id is a member of all active required channels.
        Leverages Redis cache first, falling back to Telegram Bot API.
        Returns: (has_joined_all, list_of_missing_channels).
        """
        required_channels = await self.repository.list_channels(enabled_only=True)
        if not required_channels:
            return True, []

        missing_channels: List[RequiredChannel] = []

        for channel in required_channels:
            ch_key = self._clean_channel_key(channel)

            # 1. Check Redis cache
            cached_status = await self._get_cached_status(ch_key, user_id)
            if cached_status == "MEMBER":
                continue
            if cached_status == "NOT_MEMBER":
                missing_channels.append(channel)
                continue

            # 2. Cache miss -> query Telegram API
            target = channel.channel_id
            if channel.username and not str(target).startswith("-100"):
                target = f"@{channel.username.lstrip('@')}"

            try:
                member = await bot.get_chat_member(chat_id=target, user_id=user_id)
                if member.status in ALLOWED_STATUSES:
                    await self._set_cached_status(ch_key, user_id, "MEMBER", self.member_ttl)
                else:
                    await self._set_cached_status(ch_key, user_id, "NOT_MEMBER", self.not_member_ttl)
                    missing_channels.append(channel)
            except Exception as e:
                logger.warning(
                    f"Could not verify membership for user {user_id} in {target}: {e}"
                )
                missing_channels.append(channel)

        return len(missing_channels) == 0, missing_channels

    # --- Telegram Event Ingestion & Real-Time Auto-Unblock ---

    async def handle_chat_member_update(
        self,
        bot: Bot,
        event: ChatMemberUpdated,
        message_service: Optional[MessageService] = None,
    ) -> bool:
        """
        Handles real-time ChatMemberUpdated event from Telegram.
        Updates cache, applies out-of-order & write-amplification protection,
        and auto-unblocks users who joined all required channels.
        """
        user = event.new_chat_member.user
        if not user or user.is_bot:
            return False

        user_id = user.id

        # 1. Verify that event belongs to an active required channel
        channels = await self.repository.list_channels(enabled_only=True)
        target_channel = next((c for c in channels if self._matches_channel(c, event.chat)), None)
        if not target_channel:
            return False

        ch_key = self._clean_channel_key(target_channel)

        # 2. Write-amplification protection: only record users known to this bot
        if not await self.is_known_user(user_id):
            logger.debug(f"Ignoring ChatMemberUpdated for unknown user {user_id}")
            return False

        # 3. Out-of-order protection: reject older updates
        event_ts = int(event.date.timestamp()) if isinstance(event.date, datetime) else int(event.date)
        last_ts = await self._get_last_timestamp(ch_key, user_id)
        if last_ts is not None and event_ts < last_ts:
            logger.warning(
                f"Dropping out-of-order ChatMemberUpdated for user {user_id} in {ch_key} "
                f"(event_ts={event_ts} < last_ts={last_ts})"
            )
            return False

        await self._set_last_timestamp(ch_key, user_id, event_ts)

        new_status = event.new_chat_member.status

        # 4. Process Join
        if new_status in ALLOWED_STATUSES:
            logger.info(f"User {user_id} joined channel {ch_key} (status={new_status})")
            await self._set_cached_status(ch_key, user_id, "MEMBER", self.member_ttl)

            # Check if all required channels are now satisfied
            has_joined_all, _ = await self.check_user_membership(bot, user_id)
            if has_joined_all:
                logger.info(f"User {user_id} verified in all required channels! Executing auto-unblock.")

                # Delete prompt message if one was saved
                prompt = await self.get_and_clear_must_join_prompt(user_id)
                if prompt:
                    chat_id, msg_id = prompt
                    try:
                        await bot.delete_message(chat_id=chat_id, message_id=msg_id)
                        logger.info(f"Deleted must-join prompt {msg_id} in chat {chat_id}")
                    except Exception as e:
                        logger.debug(f"Could not delete prompt message: {e}")

                # Deliver welcome message
                if message_service:
                    welcome_text = await message_service.get_welcome_message(user)
                else:
                    from app.services.message_service import DEFAULT_WELCOME_MESSAGE, MessageService as MS
                    welcome_text = MS.render_template(DEFAULT_WELCOME_MESSAGE, user)

                try:
                    await bot.send_message(
                        chat_id=user_id,
                        text=f"✅ <b>Membership Verified!</b>\n\n{welcome_text}",
                        parse_mode="HTML",
                    )
                    logger.info(f"Delivered Welcome message to auto-unblocked user {user_id}")
                except Exception as e:
                    logger.warning(f"Could not send welcome message to user {user_id}: {e}")

            return True

        # 5. Process Leave or Kick
        elif new_status in DISALLOWED_STATUSES:
            logger.info(f"User {user_id} left channel {ch_key} (status={new_status})")
            await self._set_cached_status(ch_key, user_id, "NOT_MEMBER", self.not_member_ttl)
            return True

        return False
