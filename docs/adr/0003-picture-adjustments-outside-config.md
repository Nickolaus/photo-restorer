# Picture adjustments live outside `config.toml`

`config.toml` keeps the settings of a set and its boxes, written by people. Changes for single pictures go into
a file the program manages, with their reason, author and history. They win over the base settings, and the
command line reads them too. Overrides in `config.toml` could express the same, but hundreds of them, made by an
agent in several rounds, would make the file unreadable and have no place for the history.
