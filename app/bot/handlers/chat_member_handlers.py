"""Handlers for Telegram ChatMemberUpdated events."""

import logging
from aiogram import Bot, Router
from aiogram.types import ChatMemberUpdated

from app.services.message_service import MessageService
from app.services.must_join_service import MustJoinService

logger = logging.getLogger(__name__)

router = Router(name="chat_member_router")


@router.chat_member()
async def handle_channel_member_updated(
    event: ChatMemberUpdated,
    bot: Bot,
    must_join_service: MustJoinService,
    message_service: MessageService,
) -> None:
    """Processes real-time channel membership updates and triggers auto-unblock."""
    try:
        await must_join_service.handle_chat_member_update(
            bot=bot,
            event=event,
            message_service=message_service,
        )
    except Exception as e:
        logger.exception(f"Error handling ChatMemberUpdated event: {e}")
