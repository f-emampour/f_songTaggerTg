"""Tests for MustJoinService, Redis caching, event-driven updates, and real-time auto-unblock."""

from datetime import datetime, timezone
import time
from unittest.mock import AsyncMock, MagicMock
from aiogram.enums import ChatMemberStatus
from aiogram.types import Chat, ChatMemberUpdated, ChatMemberMember, ChatMemberLeft, Message, User
import pytest

from app.database.repository import DatabaseRepository
from app.services.must_join_service import MustJoinService
from app.services.message_service import MessageService
from app.bot.middleware.must_join_middleware import MustJoinMiddleware
from app.bot.keyboards.must_join_menu import get_must_join_keyboard
from app.bot.handlers.chat_member_handlers import handle_channel_member_updated
from app.config import Settings


@pytest.mark.asyncio
async def test_must_join_evaluation(test_repo: DatabaseRepository):
    service = MustJoinService(test_repo)

    # 1. No required channels configured -> always True
    mock_bot = MagicMock()
    has_joined, missing = await service.check_user_membership(mock_bot, 12345)
    assert has_joined is True
    assert len(missing) == 0

    # 2. Add required channels
    await test_repo.add_channel("@chan1", username="chan1")
    await test_repo.add_channel("@chan2", username="chan2")

    # Case A: User 101 is member of both
    mock_bot.get_chat_member = AsyncMock(
        return_value=MagicMock(status=ChatMemberStatus.MEMBER)
    )
    has_joined, missing = await service.check_user_membership(mock_bot, 101)
    assert has_joined is True
    assert len(missing) == 0

    # Case B: User 102 left chan2
    async def fake_get_chat_member(chat_id, user_id):
        if "chan2" in chat_id:
            return MagicMock(status=ChatMemberStatus.LEFT)
        return MagicMock(status=ChatMemberStatus.MEMBER)

    mock_bot.get_chat_member = AsyncMock(side_effect=fake_get_chat_member)
    has_joined, missing = await service.check_user_membership(mock_bot, 102)
    assert has_joined is False
    assert len(missing) == 1
    assert missing[0].channel_id == "@chan2"


@pytest.mark.asyncio
async def test_must_join_cache_ttl_and_hits(test_repo: DatabaseRepository):
    """Verifies that MEMBER is cached for 24h and NOT_MEMBER is cached for 30s."""
    service = MustJoinService(test_repo, member_ttl=86400, not_member_ttl=30)
    await test_repo.add_channel("@chan_ttl", username="chan_ttl")

    mock_bot = MagicMock()
    mock_bot.get_chat_member = AsyncMock(return_value=MagicMock(status=ChatMemberStatus.MEMBER))

    # First call: cache miss, calls Telegram API
    has_joined, _ = await service.check_user_membership(mock_bot, 501)
    assert has_joined is True
    assert mock_bot.get_chat_member.call_count == 1

    # Second call: cache hit, does NOT call Telegram API
    has_joined, _ = await service.check_user_membership(mock_bot, 501)
    assert has_joined is True
    assert mock_bot.get_chat_member.call_count == 1

    # Check cached status directly
    status = await service._get_cached_status("chan_ttl", 501)
    assert status == "MEMBER"

    # Non-member caching
    mock_bot.get_chat_member = AsyncMock(return_value=MagicMock(status=ChatMemberStatus.LEFT))
    has_joined, missing = await service.check_user_membership(mock_bot, 502)
    assert has_joined is False
    assert mock_bot.get_chat_member.call_count == 1

    # Second call for non-member is also a cache hit
    has_joined, _ = await service.check_user_membership(mock_bot, 502)
    assert has_joined is False
    assert mock_bot.get_chat_member.call_count == 1
    assert await service._get_cached_status("chan_ttl", 502) == "NOT_MEMBER"


@pytest.mark.asyncio
async def test_write_amplification_protection(test_repo: DatabaseRepository):
    """Verifies that ChatMemberUpdated events for users not in known_users are ignored."""
    service = MustJoinService(test_repo)
    msg_service = MessageService(test_repo)
    await test_repo.add_channel("@write_guard", username="write_guard")

    mock_bot = MagicMock()
    mock_bot.send_message = AsyncMock()

    # Create ChatMemberUpdated event for an UNKNOWN user
    unknown_user = User(id=999999, is_bot=False, first_name="Stranger")
    chat = Chat(id=-1001234567, type="channel", username="write_guard")
    event = MagicMock(spec=ChatMemberUpdated)
    event.chat = chat
    event.date = datetime.now(timezone.utc)
    event.new_chat_member = MagicMock(spec=ChatMemberMember)
    event.new_chat_member.user = unknown_user
    event.new_chat_member.status = ChatMemberStatus.MEMBER

    # Unknown user event should be ignored
    handled = await service.handle_chat_member_update(mock_bot, event, msg_service)
    assert handled is False
    assert await service._get_cached_status("write_guard", 999999) is None

    # Now mark user as known
    await service.record_known_user(999999)
    assert await service.is_known_user(999999) is True

    # Known user event should be processed!
    handled = await service.handle_chat_member_update(mock_bot, event, msg_service)
    assert handled is True
    assert await service._get_cached_status("write_guard", 999999) == "MEMBER"


@pytest.mark.asyncio
async def test_out_of_order_protection(test_repo: DatabaseRepository):
    """Verifies that older ChatMemberUpdated events are dropped if a newer one was already processed."""
    service = MustJoinService(test_repo)
    await test_repo.add_channel("@order_guard", username="order_guard")

    user = User(id=777, is_bot=False, first_name="Alice")
    await service.record_known_user(777)

    chat = Chat(id=-100111222, type="channel", username="order_guard")
    mock_bot = MagicMock()

    # Event 1: at timestamp 2000 -> User joins
    ev1 = MagicMock(spec=ChatMemberUpdated)
    ev1.chat = chat
    ev1.date = datetime.fromtimestamp(2000, tz=timezone.utc)
    ev1.new_chat_member = MagicMock(status=ChatMemberStatus.MEMBER, user=user)

    res1 = await service.handle_chat_member_update(mock_bot, ev1)
    assert res1 is True
    assert await service._get_cached_status("order_guard", 777) == "MEMBER"

    # Event 2: Stale/delayed update at timestamp 1500 saying user LEFT
    ev2 = MagicMock(spec=ChatMemberUpdated)
    ev2.chat = chat
    ev2.date = datetime.fromtimestamp(1500, tz=timezone.utc)
    ev2.new_chat_member = MagicMock(status=ChatMemberStatus.LEFT, user=user)

    res2 = await service.handle_chat_member_update(mock_bot, ev2)
    assert res2 is False  # Dropped!
    # Status must still be MEMBER, not overwritten by stale event
    assert await service._get_cached_status("order_guard", 777) == "MEMBER"


@pytest.mark.asyncio
async def test_middleware_access_control_and_prompt_saving(test_repo: DatabaseRepository):
    service = MustJoinService(test_repo)
    middleware = MustJoinMiddleware(service)
    await test_repo.add_channel("@mustjoin", username="mustjoin")

    settings = Settings(bot_token="test", admin_ids=[999])
    mock_bot = MagicMock()
    mock_bot.get_chat_member = AsyncMock(return_value=MagicMock(status=ChatMemberStatus.LEFT))

    handler_called = False
    async def dummy_handler(event, data):
        nonlocal handler_called
        handler_called = True
        return "OK"

    # 1. Banned user -> blocked
    await test_repo.ban_user(user_id=666, reason="Bad actor")
    mock_msg = MagicMock(spec=Message)
    mock_msg.reply = AsyncMock()

    data = {
        "event_from_user": MagicMock(id=666, is_bot=False),
        "bot": mock_bot,
        "settings": settings,
    }
    result = await middleware(dummy_handler, mock_msg, data)
    assert result is None
    assert handler_called is False
    assert "banned" in mock_msg.reply.call_args[0][0].lower()

    # 2. Whitelisted user -> allowed
    await test_repo.add_to_whitelist(user_id=777, reason="VIP")
    data["event_from_user"] = MagicMock(id=777, is_bot=False)
    result = await middleware(dummy_handler, mock_msg, data)
    assert result == "OK"
    assert handler_called is True

    # 3. Admin user -> allowed
    data["event_from_user"] = MagicMock(id=999, is_bot=False)
    handler_called = False
    result = await middleware(dummy_handler, mock_msg, data)
    assert result == "OK"
    assert handler_called is True

    # 4. Unjoined normal user -> blocked, prompt message ID saved
    handler_called = False
    sent_prompt = MagicMock(chat=MagicMock(id=-500), message_id=8888)
    mock_msg.reply = AsyncMock(return_value=sent_prompt)
    data["event_from_user"] = MagicMock(id=1234, is_bot=False)

    result = await middleware(dummy_handler, mock_msg, data)
    assert result is None
    assert handler_called is False
    mock_msg.reply.assert_called_once()

    # Verify user was added to known_users
    assert await service.is_known_user(1234) is True

    # Verify prompt message was saved
    prompt = await service.get_and_clear_must_join_prompt(1234)
    assert prompt == (-500, 8888)


@pytest.mark.asyncio
async def test_realtime_auto_unblock_flow(test_repo: DatabaseRepository):
    """End-to-end test of real-time auto-unblock via ChatMemberUpdated."""
    service = MustJoinService(test_repo)
    msg_service = MessageService(test_repo)
    middleware = MustJoinMiddleware(service, msg_service)
    await test_repo.add_channel("@autochannel", title="Auto Channel", username="autochannel")

    settings = Settings(bot_token="test", admin_ids=[999])
    mock_bot = MagicMock()
    mock_bot.get_chat_member = AsyncMock(return_value=MagicMock(status=ChatMemberStatus.LEFT))
    mock_bot.delete_message = AsyncMock()
    mock_bot.send_message = AsyncMock()

    user = User(id=4321, is_bot=False, first_name="Farzad")
    start_msg = MagicMock(spec=Message)
    start_msg.text = "/start"
    sent_prompt = MagicMock(chat=MagicMock(id=4321), message_id=1234)
    start_msg.reply = AsyncMock(return_value=sent_prompt)

    data = {
        "event_from_user": user,
        "bot": mock_bot,
        "settings": settings,
    }

    async def dummy_start(event, data):
        return "PROCESSED_AUDIO"

    # Step 1: User sends /start while not joined -> middleware blocks and saves prompt
    res = await middleware(dummy_start, start_msg, data)
    assert res is None
    start_msg.reply.assert_called_once()
    assert await service.is_known_user(4321) is True

    # Step 2: User joins the channel on Telegram -> ChatMemberUpdated event fires!
    chat = Chat(id=-1009876543, type="channel", username="autochannel")
    event = MagicMock(spec=ChatMemberUpdated)
    event.chat = chat
    event.date = datetime.now(timezone.utc)
    event.new_chat_member = MagicMock(spec=ChatMemberMember)
    event.new_chat_member.user = user
    event.new_chat_member.status = ChatMemberStatus.MEMBER

    # Ingest event through chat_member handler
    await handle_channel_member_updated(event, mock_bot, service, msg_service)

    # 1. Prompt message was automatically deleted
    mock_bot.delete_message.assert_called_once_with(chat_id=4321, message_id=1234)

    # 2. Welcome / Unblocked message was delivered to user
    mock_bot.send_message.assert_called_once()
    sent_text = mock_bot.send_message.call_args[1]["text"]
    assert "Membership Verified!" in sent_text
    assert "Farzad" in sent_text

    # 3. User is now cached as MEMBER -> Subsequent interaction immediately passes!
    start_msg.reply.reset_mock()
    res2 = await middleware(dummy_start, start_msg, data)
    assert res2 == "PROCESSED_AUDIO"
    start_msg.reply.assert_not_called()


def test_must_join_keyboard_has_no_verify_button():
    """Requirement 3: Verify the keyboard contains only channel URLs and NO 'I've joined' button."""
    from app.database.models import RequiredChannel

    channels = [
        RequiredChannel(channel_id="@test1", username="test1", title="Channel One", invite_link="https://t.me/test1"),
        RequiredChannel(channel_id="@test2", username="test2", title="Channel Two", invite_link="https://t.me/test2"),
    ]
    kb = get_must_join_keyboard(channels)
    all_buttons = [btn for row in kb.inline_keyboard for btn in row]

    # Exactly 2 channel buttons
    assert len(all_buttons) == 2
    assert all_buttons[0].text == "Channel One"
    assert all_buttons[0].url == "https://t.me/test1"
    assert all_buttons[1].text == "Channel Two"
    assert all_buttons[1].url == "https://t.me/test2"

    # Must NOT have any callback button (e.g. "I've joined")
    for btn in all_buttons:
        assert btn.callback_data is None or "must_join_verify" not in btn.callback_data


