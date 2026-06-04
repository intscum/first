def register_topic(session, topic_name: str, callback):
    sub = session.declare_subscriber(topic_name, callback)
    return sub
