from __future__ import annotations

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS creators (
  id TEXT PRIMARY KEY,
  payload TEXT NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS candidates (
  id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL UNIQUE,
  creator_id TEXT NOT NULL,
  state TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_state ON candidates(state);
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  model_version TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outcomes (
  candidate_id TEXT PRIMARY KEY,
  views_12h INTEGER NOT NULL,
  likes_12h INTEGER NOT NULL,
  comments_12h INTEGER NOT NULL,
  captured_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metric_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  bvid TEXT NOT NULL,
  window TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  visibility TEXT NOT NULL,
  views INTEGER,
  likes INTEGER,
  comments INTEGER,
  coins INTEGER,
  favorites INTEGER,
  danmaku INTEGER,
  shares INTEGER,
  source TEXT NOT NULL,
  error TEXT NOT NULL DEFAULT '',
  raw_payload TEXT NOT NULL DEFAULT '{}',
  UNIQUE(candidate_id, bvid, window)
);
CREATE INDEX IF NOT EXISTS idx_metric_snapshots_candidate
  ON metric_snapshots(candidate_id, observed_at);
CREATE INDEX IF NOT EXISTS idx_metric_snapshots_bvid
  ON metric_snapshots(bvid, observed_at);
CREATE TABLE IF NOT EXISTS creator_metric_snapshots (
  metric_snapshot_id INTEGER PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  bvid TEXT NOT NULL,
  window TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  analytics_status TEXT NOT NULL,
  hourly_ready INTEGER NOT NULL DEFAULT 0,
  daily_ready INTEGER NOT NULL DEFAULT 0,
  account_followers INTEGER,
  cover_click_rate REAL,
  cover_click_fan_rate REAL,
  cover_click_visitor_rate REAL,
  bounce_3s_rate REAL,
  bounce_3s_fan_rate REAL,
  bounce_3s_visitor_rate REAL,
  interaction_rate REAL,
  interaction_fan_rate REAL,
  interaction_visitor_rate REAL,
  audience_fan_rate REAL,
  audience_visitor_rate REAL,
  play_to_follower_rate REAL,
  followers_gained INTEGER,
  followers_lost INTEGER,
  average_progress_seconds INTEGER,
  average_progress_ratio REAL,
  video_duration_seconds INTEGER,
  positive_interaction_score REAL,
  exposure_base_index REAL,
  negative_index_complete INTEGER NOT NULL DEFAULT 0,
  raw_payload TEXT NOT NULL DEFAULT '{}',
  UNIQUE(candidate_id,bvid,window),
  FOREIGN KEY(metric_snapshot_id) REFERENCES metric_snapshots(id)
);
CREATE INDEX IF NOT EXISTS idx_creator_metrics_candidate
  ON creator_metric_snapshots(candidate_id, observed_at);
CREATE TABLE IF NOT EXISTS hourly_play_growth (
  candidate_id TEXT NOT NULL,
  bvid TEXT NOT NULL,
  hour_timestamp INTEGER NOT NULL,
  play_increment INTEGER NOT NULL,
  secondary_increment INTEGER,
  source_window TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id,bvid,hour_timestamp)
);
CREATE INDEX IF NOT EXISTS idx_hourly_play_growth_candidate
  ON hourly_play_growth(candidate_id,hour_timestamp);
CREATE TABLE IF NOT EXISTS audience_retention_points (
  candidate_id TEXT NOT NULL,
  bvid TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  point_index INTEGER NOT NULL,
  time_key REAL,
  audience_value REAL,
  audience_total REAL,
  segment_type TEXT NOT NULL DEFAULT '',
  PRIMARY KEY(candidate_id,bvid,observed_at,point_index)
);
CREATE INDEX IF NOT EXISTS idx_retention_candidate
  ON audience_retention_points(candidate_id,observed_at);
CREATE TABLE IF NOT EXISTS feedback_analysis_runs (
  id TEXT PRIMARY KEY,
  protocol TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  status TEXT NOT NULL,
  model TEXT NOT NULL DEFAULT '',
  input_payload TEXT NOT NULL DEFAULT '{}',
  result TEXT NOT NULL DEFAULT '{}',
  error TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  finished_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_feedback_analysis_created
  ON feedback_analysis_runs(created_at DESC);
CREATE TABLE IF NOT EXISTS strategy_proposals (
  id TEXT PRIMARY KEY,
  analysis_run_id TEXT NOT NULL,
  protocol TEXT NOT NULL,
  status TEXT NOT NULL,
  base_profile TEXT NOT NULL,
  proposal TEXT NOT NULL,
  review_note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  reviewed_at TEXT NOT NULL DEFAULT '',
  applied_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_strategy_proposals_created
  ON strategy_proposals(created_at DESC);
CREATE TABLE IF NOT EXISTS strategy_profiles (
  version TEXT PRIMARY KEY,
  parent_version TEXT NOT NULL,
  source_proposal_id TEXT NOT NULL,
  status TEXT NOT NULL,
  profile TEXT NOT NULL,
  created_at TEXT NOT NULL,
  activated_at TEXT NOT NULL DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_strategy_profile_active
  ON strategy_profiles(status) WHERE status='active';
CREATE TABLE IF NOT EXISTS artifacts (
  candidate_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  metadata TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id, kind)
);
CREATE TABLE IF NOT EXISTS stage_receipts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  stage TEXT NOT NULL,
  status TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  payload TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dedupe_checks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_type TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  checked_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dedupe_entity
  ON dedupe_checks(entity_type, entity_id, id);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  result TEXT NOT NULL DEFAULT '{}',
  priority INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  available_at TEXT NOT NULL,
  lease_owner TEXT NOT NULL DEFAULT '',
  lease_until TEXT NOT NULL DEFAULT '',
  last_error TEXT NOT NULL DEFAULT '',
  idempotency_key TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim
  ON jobs(status, available_at, priority DESC, created_at);
CREATE TABLE IF NOT EXISTS production_faults (
  id TEXT PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  campaign_id TEXT NOT NULL DEFAULT '',
  campaign_round INTEGER NOT NULL DEFAULT 0,
  dag_job_id TEXT NOT NULL DEFAULT '',
  failed_job_id TEXT NOT NULL UNIQUE,
  failed_stage TEXT NOT NULL,
  error TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  snapshot TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  resolved_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_production_faults_status
  ON production_faults(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_production_faults_candidate
  ON production_faults(candidate_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS module_test_suites (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  module_id TEXT NOT NULL,
  module_version TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  case_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_module_test_suites_module
  ON module_test_suites(module_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS module_test_cases (
  id TEXT PRIMARY KEY,
  suite_id TEXT NOT NULL,
  fault_id TEXT NOT NULL,
  candidate_id TEXT NOT NULL,
  module_id TEXT NOT NULL,
  input_snapshot TEXT NOT NULL,
  expected TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(suite_id, fault_id)
);
CREATE INDEX IF NOT EXISTS idx_module_test_cases_suite
  ON module_test_cases(suite_id, created_at);
CREATE TABLE IF NOT EXISTS module_test_runs (
  id TEXT PRIMARY KEY,
  suite_id TEXT NOT NULL,
  module_id TEXT NOT NULL,
  module_version TEXT NOT NULL,
  status TEXT NOT NULL,
  job_id TEXT NOT NULL DEFAULT '',
  summary TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  started_at TEXT NOT NULL DEFAULT '',
  finished_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_module_test_runs_suite
  ON module_test_runs(suite_id, created_at DESC);
CREATE TABLE IF NOT EXISTS module_test_results (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  case_id TEXT NOT NULL,
  status TEXT NOT NULL,
  error TEXT NOT NULL DEFAULT '',
  evidence TEXT NOT NULL DEFAULT '{}',
  started_at TEXT NOT NULL,
  finished_at TEXT NOT NULL,
  UNIQUE(run_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_module_test_results_run
  ON module_test_results(run_id, id);
CREATE TABLE IF NOT EXISTS runtime_controls (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  event TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id);
CREATE TRIGGER IF NOT EXISTS trg_archive_production_fault_after_dead
AFTER UPDATE OF status ON jobs
WHEN NEW.status='dead' AND OLD.status<>'dead'
 AND COALESCE(json_extract(NEW.payload,'$.candidate_id'),'')<>''
 AND (NEW.kind='candidate.production'
      OR NEW.kind LIKE 'candidate.production.%')
BEGIN
  INSERT INTO production_faults(
    id,candidate_id,campaign_id,campaign_round,dag_job_id,failed_job_id,
    failed_stage,error,status,snapshot,created_at,updated_at
  ) VALUES(
    NEW.id,
    json_extract(NEW.payload,'$.candidate_id'),
    COALESCE(json_extract(NEW.payload,'$.campaign_id'),''),
    COALESCE(json_extract(NEW.payload,'$.campaign_round'),0),
    COALESCE(json_extract(NEW.payload,'$.dag_job_id'),''),
    NEW.id,
    COALESCE(json_extract(NEW.payload,'$.stage_id'),NEW.kind),
    NEW.last_error,
    'open',
    json_object(
      'protocol','production-fault-trigger-v1',
      'candidate',json(COALESCE((
        SELECT payload FROM candidates
        WHERE id=json_extract(NEW.payload,'$.candidate_id')
      ),'{}')),
      'candidate_state_before_fault',COALESCE((
        SELECT state FROM candidates
        WHERE id=json_extract(NEW.payload,'$.candidate_id')
      ),''),
      'failed_job',json_object(
        'id',NEW.id,'kind',NEW.kind,'status','dead',
        'attempts',NEW.attempts,'max_attempts',NEW.max_attempts
      ),
      'cancelled_job_ids',json(COALESCE((
        SELECT json_group_array(id) FROM jobs
        WHERE id<>NEW.id AND status IN ('queued','running','blocked')
        AND (kind='candidate.production'
             OR kind LIKE 'candidate.production.%')
        AND json_extract(payload,'$.candidate_id')=
            json_extract(NEW.payload,'$.candidate_id')
      ),'[]')),
      'artifacts',json(COALESCE((
        SELECT json_group_array(json_object(
          'kind',kind,'path',path,'metadata',json(metadata),
          'created_at',created_at
        )) FROM artifacts
        WHERE candidate_id=json_extract(NEW.payload,'$.candidate_id')
      ),'[]')),
      'stage_receipts',json(COALESCE((
        SELECT json_group_array(json_object(
          'stage',stage,'status',status,'input_hash',input_hash,
          'payload',json(payload),'started_at',started_at,
          'finished_at',finished_at
        )) FROM stage_receipts
        WHERE candidate_id=json_extract(NEW.payload,'$.candidate_id')
      ),'[]'))
    ),
    NEW.updated_at,
    NEW.updated_at
  ) ON CONFLICT(failed_job_id) DO UPDATE SET
    failed_stage=excluded.failed_stage,
    error=excluded.error,
    status='open',
    snapshot=excluded.snapshot,
    updated_at=excluded.updated_at,
    resolved_at='';

  INSERT INTO job_events(job_id,event,payload,created_at)
  SELECT id,'archived_to_fault_library',json_object(
    'failed_job_id',NEW.id,
    'failed_stage',COALESCE(json_extract(NEW.payload,'$.stage_id'),NEW.kind)
  ),NEW.updated_at
  FROM jobs
  WHERE id<>NEW.id AND status IN ('queued','running','blocked')
  AND (kind='candidate.production'
       OR kind LIKE 'candidate.production.%')
  AND json_extract(payload,'$.candidate_id')=
      json_extract(NEW.payload,'$.candidate_id');

  UPDATE jobs SET status='cancelled',lease_owner='',lease_until='',
    updated_at=NEW.updated_at
  WHERE id<>NEW.id AND status IN ('queued','running','blocked')
  AND (kind='candidate.production'
       OR kind LIKE 'candidate.production.%')
  AND json_extract(payload,'$.candidate_id')=
      json_extract(NEW.payload,'$.candidate_id');

  UPDATE candidates SET state='failed',payload=json_set(
    payload,
    '$.state','failed',
    '$.metadata.production_fault',json_object(
      'id',NEW.id,'status','open',
      'failed_stage',COALESCE(json_extract(NEW.payload,'$.stage_id'),NEW.kind),
      'failed_job_id',NEW.id,'error',substr(NEW.last_error,1,1000),
      'archived_at',NEW.updated_at
    )
  ) WHERE id=json_extract(NEW.payload,'$.candidate_id');

  INSERT INTO job_events(job_id,event,payload,created_at) VALUES(
    NEW.id,'production_fault_archived',json_object(
      'fault_id',NEW.id,
      'candidate_id',json_extract(NEW.payload,'$.candidate_id'),
      'failed_stage',COALESCE(json_extract(NEW.payload,'$.stage_id'),NEW.kind)
    ),NEW.updated_at
  );
END;
CREATE TABLE IF NOT EXISTS job_dependencies (
  job_id TEXT NOT NULL,
  dependency_job_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY(job_id, dependency_job_id)
);
CREATE INDEX IF NOT EXISTS idx_job_dependencies_dependency
  ON job_dependencies(dependency_job_id, job_id);
CREATE TABLE IF NOT EXISTS resource_leases (
  resource TEXT NOT NULL,
  slot INTEGER NOT NULL,
  owner TEXT NOT NULL,
  lease_until TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(resource, slot)
);
CREATE INDEX IF NOT EXISTS idx_resource_leases_expiry
  ON resource_leases(lease_until);
CREATE TABLE IF NOT EXISTS radar_runs (
  id TEXT PRIMARY KEY,
  provider TEXT NOT NULL,
  status TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  finished_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS radar_items (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  source TEXT NOT NULL,
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  rank INTEGER NOT NULL,
  hot_score REAL NOT NULL,
  topics TEXT NOT NULL,
  payload TEXT NOT NULL,
  discovered_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_radar_score
  ON radar_items(hot_score DESC, discovered_at DESC);
CREATE TABLE IF NOT EXISTS selection_batches (
  id TEXT PRIMARY KEY,
  seed TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  status TEXT NOT NULL,
  selected_candidate_id TEXT NOT NULL DEFAULT '',
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_selection_batches_created
  ON selection_batches(created_at DESC);
CREATE TABLE IF NOT EXISTS candidate_selection_scores (
  candidate_id TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  total_score REAL NOT NULL,
  pool_status TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id, scoring_version)
);
CREATE INDEX IF NOT EXISTS idx_candidate_selection_pool
  ON candidate_selection_scores(scoring_version, pool_status, total_score DESC);
CREATE TABLE IF NOT EXISTS schema_migrations (
  version TEXT PRIMARY KEY,
  applied_at TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_migrations(version, applied_at)
VALUES('localization-runs-v1', CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS localization_runs (
  id TEXT PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  job_id TEXT NOT NULL DEFAULT '',
  engine_id TEXT NOT NULL,
  engine_version TEXT NOT NULL,
  profile TEXT NOT NULL,
  status TEXT NOT NULL,
  external_run_id TEXT NOT NULL DEFAULT '',
  idempotency_key TEXT NOT NULL UNIQUE,
  input_hash TEXT NOT NULL,
  configuration_fingerprint TEXT NOT NULL,
  quality_gate_version TEXT NOT NULL,
  request TEXT NOT NULL,
  checkpoint TEXT NOT NULL DEFAULT '{}',
  result TEXT NOT NULL DEFAULT '{}',
  last_error TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_localization_runs_candidate
  ON localization_runs(candidate_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_localization_runs_status
  ON localization_runs(status, updated_at);
CREATE TABLE IF NOT EXISTS artifact_versions (
  id TEXT PRIMARY KEY,
  candidate_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  schema_version TEXT NOT NULL,
  metadata TEXT NOT NULL,
  created_at TEXT NOT NULL,
  promoted_at TEXT NOT NULL DEFAULT '',
  UNIQUE(run_id, kind)
);
CREATE INDEX IF NOT EXISTS idx_artifact_versions_candidate
  ON artifact_versions(candidate_id, created_at DESC);
"""
