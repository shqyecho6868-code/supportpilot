"""Stand-in for the store's payment provider and carriers: two MCP servers in a process of their own.

They keep their own books (SQLite), so the assistant's database and the provider's can disagree, as in
real life. Faults can be injected per tool to show what happens when a call times out, breaks off or
arrives late. Everything here is mock data. The assistant only reaches it over MCP (``remote.py``).
"""
