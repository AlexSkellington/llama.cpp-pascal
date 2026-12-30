# Pascal category registry

Each category moves to a file named after its category. Categories that
have yet to migrate still use the legacy patch and switch tables.

A category file has a category name, a list of patches, and a list of
switches. Records retain the patch and switch table fields. A patch
controlled by a mode switch also supplies its allowed modes, including
off, and its default mode. Use `legacy_probes` for historical identifiers
whose probes remain while callers migrate.

Use `scripts/pascal/registry.py --combined` to export both combined
tables. The existing `patches.py` and `switches.py` commands accept the
combined data. The registry command also accepts `--check` and `--update` to
check or regenerate the existing documentation. Migrated switch tables
are generated next to their category registry files.

The runtime reports use `mode` for the selected configuration and
`fired_by_mode` for actual dispatches. The existing `fired` total and `skipped`
reasons remain available. Selecting a mode honors `LLAMA_PASCAL_OFF`.

