"""One adapter per streaming framework. Each has a Backend (load once, open sessions) and a Session (feed, flush,
close) that turns the framework's output into rt_whisper.events on the session's EventLog."""
