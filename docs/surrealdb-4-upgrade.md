# SurrealDB 4 upgrade

GraphRAG now embeds SurrealDB 4, which replaced RocksDB with SurrealKV. New
databases need nothing special. A database written by an earlier build is
refused until you convert it once.

## Convert an existing database

1. Stop every GraphRAG process that uses the database, including `serve`.
2. Optional but wise: `graphrag backup` with the **old** build.
3. Run any local command once with the opt-in, for example:

   ```sh
   GRAPHRAG_UPGRADE_STORE=1 graphrag stats
   ```

4. Check the counts, then use GraphRAG normally without the variable.

The original is copied to `<database>.surrealdb-3-backup` first, and the
conversion refuses to start if that directory already exists. You need free
space for about three copies: the backup, SurrealDB's own `_rocksdb_backup/`
inside the database, and the converted files. Delete both backups when happy.
If a conversion is interrupted, run the same command again: it resumes and keeps
the original backup.

**To go back:** move the converted directory away, rename the
`.surrealdb-3-backup` directory to the original name, and run the old build.
Anything written after converting stays behind.

SurrealDB calls this conversion experimental. If it fails, restore a portable
backup made by the old build into a new path: `graphrag backup restore`.

## What changed underneath

- **Compatibility level 3:** converted databases stay on SurrealDB's level 3
  rules, so new ones are created there too. Level 4 rejects the `DEFINE FIELD`
  statements in existing, checksummed migrations.
- **Durability:** release builds sync each commit to disk. Creating a database
  runs every migration, so the first start takes a few seconds on macOS. Debug
  builds leave syncing to the OS and can lose recent writes on power loss.
- **Vectors:** exact search ignores stored vectors that are empty or contain NaN,
  and rejects such query vectors.
- **Lookups inside functions, events and blocks:** SurrealDB 4 uses an index for
  a value bound inside a block only if the index covers that one field, and there
  never for `DELETE ... WHERE` or `UPDATE ... WHERE`. Literals and query parameters
  are not affected. Migration v029 adds single-field
  indexes. In new SurrealQL, write `DELETE (SELECT VALUE id FROM t WHERE f = $x)`
  and check with `EXPLAIN FULL`: a `TableScan` there reads the table on every call.
- **Portable restore is slower:** a 270,000-record archive takes about 10 minutes,
  up from 3. Converting a database in place takes seconds.
