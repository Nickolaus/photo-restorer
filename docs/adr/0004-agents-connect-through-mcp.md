# Agents connect through MCP

Users add `phr` as an MCP server to the agent they already use, and start that agent themselves. The program
never sees a login. Some providers do not allow other programs to use a consumer subscription, or leave it
unclear, so an agent panel inside the GUI comes later and only for providers that permit it.

The server offers no way to approve, delete, change folders, start a full run or turn on face restoration. An
agent with its own shell can still call `phr` directly, so this protects against mistakes, not against intent.
