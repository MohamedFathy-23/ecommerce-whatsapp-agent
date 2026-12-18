"""WhatsApp front-end built on Neonize.

First run prints a QR code in the terminal: WhatsApp > Linked devices > Link a
device. The login is stored in WHATSAPP_SESSION_DB so later runs reconnect
without a new QR.

Each sender gets an isolated conversation and cart, keyed by their WhatsApp ID
(see ``agent.customer_sessions``).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import config
from agent import get_agent

logger = logging.getLogger("whatsapp-bot")

WORKERS = 8  # customers are served concurrently; one customer is serialised by its session lock
_pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="wa-worker")

UNSUPPORTED_AR = "أستطيع حاليًا التعامل مع الرسائل النصية فقط. من فضلك اكتب طلبك."
UNSUPPORTED_EN = "I can only handle text messages for now. Please type your request."


def extract_text(message_ev) -> str:
    """Plain text of an incoming message (normal or extended/reply text)."""
    msg = message_ev.Message
    return (msg.conversation or msg.extendedTextMessage.text or "").strip()


def process_message(client, message_ev) -> None:
    """Runs in a worker thread: ask the agent and send the reply."""
    source = message_ev.Info.MessageSource
    chat = source.Chat
    sender = source.Sender.User or chat.User
    try:
        text = extract_text(message_ev)
        if not text:
            client.send_message(chat, UNSUPPORTED_EN)
            return
        reply = get_agent().handle_message(str(sender), text)
        client.send_message(chat, reply)
    except Exception:
        logger.exception("Failed to handle message from %s", sender)


def build_client():
    from neonize.client import NewClient
    from neonize.events import ConnectedEv, DisconnectedEv, MessageEv

    client = NewClient(config.whatsapp_session_db())

    @client.event(ConnectedEv)
    def on_connected(_: NewClient, __: ConnectedEv) -> None:
        logger.info("WhatsApp connected")

    @client.event(DisconnectedEv)
    def on_disconnected(_: NewClient, __: DisconnectedEv) -> None:
        logger.warning("WhatsApp disconnected (Neonize will try to reconnect)")

    @client.event(MessageEv)
    def on_message(cl: NewClient, message: MessageEv) -> None:
        source = message.Info.MessageSource
        if source.IsFromMe:  # ignore the bot's own messages
            return
        if source.IsGroup:  # 1:1 customer chats only
            return
        _pool.submit(process_message, cl, message)

    return client


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from neonize.events import event

    backoff = 5
    while True:
        try:
            client = build_client()
            logger.info("Starting WhatsApp client - scan the QR code if one appears")
            client.connect()
            event.wait()  # blocks while connected
            backoff = 5
        except KeyboardInterrupt:
            logger.info("Stopped by user")
            return
        except Exception:
            logger.exception("Connection failed; retrying in %ss", backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 120)


if __name__ == "__main__":
    main()
