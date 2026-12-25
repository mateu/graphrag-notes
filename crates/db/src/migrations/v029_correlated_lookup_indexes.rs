use super::Migration;

/// Keep lookups inside functions, events and blocks indexed on SurrealDB 4.
///
/// SurrealDB 4 reads a value bound inside a block through an index only when
/// that index covers the compared field alone, and there never for
/// `DELETE ... WHERE` or `UPDATE ... WHERE`. The composite indexes from earlier versions therefore
/// left every mention write scanning the lexeme tables. Add single-field
/// indexes and select the affected record IDs first.
pub(super) const MIGRATION: Migration = Migration {
    version: 29,
    name: "correlated_lookup_indexes",
    sql: r#"
DEFINE INDEX IF NOT EXISTS idx_mentions_in ON mentions FIELDS in;
DEFINE INDEX IF NOT EXISTS idx_mentions_out ON mentions FIELDS out;
DEFINE INDEX IF NOT EXISTS idx_mention_lexeme_identity ON mention_lexeme FIELDS mention_identity;
DEFINE INDEX IF NOT EXISTS idx_entity_lexeme_identity ON entity_lexeme FIELDS entity_identity;

DEFINE FUNCTION OVERWRITE fn::materialize_entity_lexemes($entity: record<entity>) {
    LET $identity = type::string($entity);
    DELETE (SELECT VALUE id FROM entity_lexeme WHERE entity_identity = $identity);
    LET $row = (SELECT * FROM $entity)[0];
    IF $row != NONE {
        LET $values = array::flatten(array::concat([$row.name, $row.canonical_name], IF type::is_array($row.metadata.aliases) THEN $row.metadata.aliases ELSE [] END, (SELECT VALUE metadata.aliases ?? [] FROM mentions WHERE out = $entity)));
        FOR $value IN $values {
            IF type::is_string($value) {
                LET $lexeme = string::trim(string::replace(string::lowercase($value), <regex>"[^\\p{L}\\p{N}]+", ' '));
                IF $lexeme != '' { INSERT INTO entity_lexeme (entity, entity_identity, lexeme) VALUES ($entity, type::string($entity), $lexeme) ON DUPLICATE KEY UPDATE entity = $entity; };
            };
        };
    };
    RETURN NONE;
};
DEFINE FUNCTION OVERWRITE fn::materialize_mention_lexemes($mention: record<mentions>) {
    LET $identity = type::string($mention);
    DELETE (SELECT VALUE id FROM mention_lexeme WHERE mention_identity = $identity);
    LET $row = (SELECT * FROM $mention)[0];
    IF $row != NONE {
        LET $entity = (SELECT canonical_name FROM $row.out)[0];
        LET $values = array::concat([$entity.canonical_name], IF type::is_array($row.metadata.aliases) THEN array::slice($row.metadata.aliases, 0, 8) ELSE [] END);
        FOR $value IN $values {
            IF type::is_string($value) {
                LET $lexeme = string::trim(string::replace(string::lowercase($value), <regex>"[^\\p{L}\\p{N}]+", ' '));
                IF $lexeme != '' { INSERT INTO mention_lexeme (mention, mention_identity, entity, note, lexeme) VALUES ($mention, type::string($mention), $row.out, $row.in, $lexeme) ON DUPLICATE KEY UPDATE entity = $row.out, note = $row.in; };
            };
        };
    };
    RETURN NONE;
};
DEFINE EVENT OVERWRITE delete_entity_lexemes ON entity WHEN $event = 'DELETE' THEN {
    LET $identity = type::string($before.id);
    DELETE (SELECT VALUE id FROM entity_lexeme WHERE entity_identity = $identity);
};
DEFINE EVENT OVERWRITE delete_mention_lexemes ON mentions WHEN $event = 'DELETE' THEN {
    LET $identity = type::string($before.id);
    DELETE (SELECT VALUE id FROM mention_lexeme WHERE mention_identity = $identity);
};
DEFINE EVENT OVERWRITE rename_mention_lexemes ON entity WHEN $event != 'DELETE' AND $before.canonical_name != $after.canonical_name THEN {
    LET $entity = $after.id;
    FOR $mention IN (SELECT VALUE id FROM mentions WHERE out = $entity) { fn::materialize_mention_lexemes($mention); };
};
DEFINE EVENT OVERWRITE delete_entity_mention_lexemes ON entity WHEN $event = 'DELETE' THEN {
    LET $entity = $before.id;
    DELETE (SELECT VALUE id FROM mention_lexeme WHERE entity = $entity);
};
"#,
};
