CREATE TABLE IF NOT EXISTS schema_version(version INTEGER PRIMARY KEY CHECK(version=2));
INSERT OR IGNORE INTO schema_version VALUES(2);
CREATE TABLE IF NOT EXISTS sessions(
 session_id TEXT PRIMARY KEY, source_identity TEXT NOT NULL UNIQUE, source_digest TEXT NOT NULL,
 metadata_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS source_files(
 session_id TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
 name TEXT NOT NULL, sha256 TEXT NOT NULL, content BLOB NOT NULL,
 PRIMARY KEY(session_id,name));
CREATE TABLE IF NOT EXISTS utterances(
 row_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
 utt_id TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER, channel TEXT NOT NULL,
 speaker_id TEXT NOT NULL, lang TEXT NOT NULL, src_text TEXT NOT NULL, mt_text TEXT NOT NULL,
 raw_json TEXT NOT NULL, ambiguous_id INTEGER NOT NULL CHECK(ambiguous_id IN (0,1)));
CREATE VIRTUAL TABLE IF NOT EXISTS utterances_words USING fts5(src_text,mt_text,tokenize='unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS utterances_trigrams USING fts5(src_text,mt_text,tokenize='trigram');
CREATE VIRTUAL TABLE IF NOT EXISTS utterances_bigrams USING fts5(terms,tokenize='unicode61 remove_diacritics 0');
CREATE TRIGGER IF NOT EXISTS utterance_bigram_insert AFTER INSERT ON utterances WHEN new.ambiguous_id=0 BEGIN
 INSERT INTO utterances_bigrams(rowid,terms) VALUES(new.row_id,malbit_cjk_bigrams(new.src_text)||' '||malbit_cjk_bigrams(new.mt_text));
END;
CREATE TRIGGER IF NOT EXISTS utterance_bigram_delete AFTER DELETE ON utterances BEGIN
 DELETE FROM utterances_bigrams WHERE rowid=old.row_id;
END;
CREATE TRIGGER IF NOT EXISTS utterance_bigram_update AFTER UPDATE ON utterances BEGIN
 DELETE FROM utterances_bigrams WHERE rowid=old.row_id;
 INSERT INTO utterances_bigrams(rowid,terms) SELECT new.row_id,malbit_cjk_bigrams(new.src_text)||' '||malbit_cjk_bigrams(new.mt_text) WHERE new.ambiguous_id=0;
END;
CREATE TRIGGER IF NOT EXISTS utterance_insert AFTER INSERT ON utterances WHEN new.ambiguous_id=0 BEGIN
 INSERT INTO utterances_words(rowid,src_text,mt_text) SELECT new.row_id,new.src_text,new.mt_text WHERE new.ambiguous_id=0;
 INSERT INTO utterances_trigrams(rowid,src_text,mt_text) SELECT new.row_id,new.src_text,new.mt_text WHERE new.ambiguous_id=0;
END;
CREATE TRIGGER IF NOT EXISTS utterance_delete AFTER DELETE ON utterances BEGIN
 DELETE FROM utterances_words WHERE rowid=old.row_id;
 DELETE FROM utterances_trigrams WHERE rowid=old.row_id;
END;
CREATE TRIGGER IF NOT EXISTS utterance_update AFTER UPDATE ON utterances BEGIN
 DELETE FROM utterances_words WHERE rowid=old.row_id;
 DELETE FROM utterances_trigrams WHERE rowid=old.row_id;
 INSERT INTO utterances_words(rowid,src_text,mt_text) SELECT new.row_id,new.src_text,new.mt_text WHERE new.ambiguous_id=0;
 INSERT INTO utterances_trigrams(rowid,src_text,mt_text) SELECT new.row_id,new.src_text,new.mt_text WHERE new.ambiguous_id=0;
END;
